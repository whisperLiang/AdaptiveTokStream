"""Compile MAE's actual GCC trendline and H264 SetRates branches in a small ABI adapter.

No WebRTC test shell, host networking or Chromium checkout. Constants, estimator
state and arithmetic are taken at build time from the checked-out upstream files.
"""

import ctypes as c
import subprocess
from pathlib import Path

from benchmarks.baselines import realtime_traditional as base

from ..config import BUILD, TARGET_BPS

MAE = Path("third_party/mae/modules")
TREND = MAE / "congestion_controller/goog_cc/trendline_estimator.cc"
H264 = MAE / "video_coding/codecs/h264/h264_encoder_impl.cc"
LIB = BUILD / "mae_gcc.so"
X264 = Path("/usr/lib/x86_64-linux-gnu/libx264.so.163")
HEADER = BUILD / "x264/usr/include/x264.h"


def extract(text, start, end):
    first = text.index(start)
    return text[first : text.index(end, first + len(start))]


def build():
    header = TREND.with_suffix(".h").read_text()
    src = TREND.read_text()
    h264 = H264.read_text()
    # Keep regression, thresholding, slope state and adaptive VBV decisions unchanged.
    units = [
        header.split("#ifndef")[0],
        """
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <deque>
#include <iostream>
#include <optional>
#include <x264.h>
namespace absl=std;
namespace rtc {
template<typename T> T SafeClamp(T x,float a,float b){return std::clamp(x,(T)a,(T)b);}
}
#define BWE_TEST_LOGGING_PLOT(...)
#define RTC_DCHECK assert
#define RTC_LOG(x) if(false) std::clog
enum class BandwidthUsage { kBwNormal, kBwUnderusing, kBwOverusing };
struct FieldTrialsView {};
struct NetworkStatePredictor {};
struct TrendlineEstimatorSettings {
  static constexpr unsigned kDefaultTrendlineWindowSize=20;
  TrendlineEstimatorSettings* Parser(){ return this; }
  const char* Encode(){ return ""; }
  explicit TrendlineEstimatorSettings(const FieldTrialsView*) {}
""",
        extract(header, "bool enable_sort", "std::unique_ptr<StructParametersParser>"),
        """
};
struct TrendlineEstimator {
  TrendlineEstimator(const FieldTrialsView*,NetworkStatePredictor*);
  ~TrendlineEstimator();
  void UpdateTrendline(double,double,int64_t,int64_t,size_t);
""",
        extract(header, "struct PacketTiming", "}  // namespace webrtc"),
        extract(src, "constexpr double kDefaultTrendlineSmoothingCoeff", "const char kBwe"),
        extract(src, "absl::optional<double> LinearFitSlope", "}  // namespace"),
        extract(
            src,
            "TrendlineEstimator::TrendlineEstimator(",
            "void TrendlineEstimator::Update(",
        ),
        extract(src, "void TrendlineEstimator::Detect(", "}  // namespace webrtc"),
        """
extern "C" {
TrendlineEstimator* create(){return new TrendlineEstimator(nullptr,nullptr);}
void destroy(TrendlineEstimator* p){delete p;}
int observe(TrendlineEstimator* p,double dr,double ds,int64_t now,double* score) {
 p->UpdateTrendline(dr,ds,0,now,0);
 *score=p->aggressive_state();
 return static_cast<int>(p->State());
}
int rates(x264_t* encoder_,int codec_mode,int bitrate_kbps,double score) {
  x264_param_t param_;
  x264_encoder_parameters(encoder_,&param_);
  struct { double is_overused_for_encoder; } parameters={score};
  param_.rc.i_bitrate=param_.rc.i_vbv_max_bitrate=bitrate_kbps;
""",
        extract(h264, "double vbv_ratio = 0.5;", "set_rate_count++;"),
        """
  return x264_encoder_reconfig(encoder_,&param_);
}
void params(x264_t* enc,int *out){
 x264_param_t p; x264_encoder_parameters(enc,&p);
 out[0]=p.rc.i_bitrate; out[1]=p.rc.i_vbv_max_bitrate; out[2]=p.rc.i_vbv_buffer_size;
 out[3]=p.i_threads; out[4]=p.i_keyint_max; out[5]=p.rc.i_rc_method;
}
}
""",
    ]
    # Expose state in the adapter instead of linking the optional network predictor.
    units[4] = units[4].replace("private:", "public:")
    code = (
        "\n".join(units)
        .replace("p->aggressive_state()", "p->hypothesis_aggresive_")
        .replace("p->State()", "p->hypothesis_")
    )
    cpp = LIB.with_suffix(".cc")
    cpp.write_text(code)
    subprocess.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-I",
            HEADER.parent,
            cpp,
            X264,
            "-o",
            LIB,
        ],
        check=True,
    )


def library():
    dll = c.CDLL(str(LIB))
    dll.create.restype = c.c_void_p
    dll.destroy.argtypes = [c.c_void_p]
    dll.destroy.restype = None
    dll.observe.argtypes = [
        c.c_void_p,
        c.c_double,
        c.c_double,
        c.c_int64,
        c.POINTER(c.c_double),
    ]
    dll.rates.argtypes = [c.c_void_p, c.c_int, c.c_int, c.c_double]
    dll.params.argtypes = [c.c_void_p, c.POINTER(c.c_int)]
    dll.params.restype = None
    return dll


class Trend(base.MaeTrendlineEstimator):
    """Use project inter-arrival grouping and the upstream C++ delay detector."""

    def __init__(self, lib):
        super().__init__()
        self.lib = lib
        self.instance = lib.create()

    def update_trendline(self, recv_delta_ms, send_delta_ms, arrival_time_ms):
        score = c.c_double()
        self.hypothesis = self.lib.observe(
            self.instance,
            recv_delta_ms,
            send_delta_ms,
            round(arrival_time_ms),
            c.byref(score),
        )
        self.hypothesis_aggressive = score.value

    def close(self):
        self.lib.destroy(self.instance)


class Encoder:
    def __init__(self, method):
        self.lib = library()
        self.mode = 4 if method == "MAE" else 2
        self.enc = base.RealtimeX264Encoder(
            1920,
            1080,
            30,
            TARGET_BPS,
            preset="superfast",
            keyint=1500,
            vbv_ms=500,
            qp_min=2,
            qp_max=60,
            threads=1,
            sliced_threads=True,
            library=X264,
        )

    def encode(self, x, i, target, score):
        kbps = int(target / 1000)
        if self.lib.rates(self.enc.enc, self.mode, kbps, score):
            raise RuntimeError("x264_encoder_reconfig failed")
        payload, key = self.enc.encode(x, i, force_idr=i == 0)
        p = (c.c_int * 6)()
        self.lib.params(self.enc.enc, p)
        return (
            payload,
            key,
            dict(
                mode=self.mode,
                requested_kbps=kbps,
                bitrate_kbps=p[0],
                maxrate_kbps=p[1],
                vbv_kbit=p[2],
                threads=p[3],
                keyint=p[4],
                rc=p[5],
            ),
        )

    def close(self):
        self.enc.close()


if __name__ == "__main__":
    build()
