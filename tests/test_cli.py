from adaptivetokstream.cli import configuration, execute, parser


def test_relative_trace_is_resolved_before_subprocess_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = parser()
    args = p.parse_args(["simulate", "--trace", "trace.txt", "--checkpoint", "ckpt.pt", "--output", "out"])
    cfg = configuration(args)
    assert cfg.network.trace_path == tmp_path / "trace.txt"
    assert cfg.codec.checkpoint == tmp_path / "ckpt.pt"


def test_registry_cli_without_model_dependencies():
    result = execute(parser().parse_args(["list-backends"]))
    assert len(result) == 7
    assert not result["sf_adaptok"]["qp_candidates"]
    assert result["sf_adaptok"]["intra_frames_per_unit"] == 4
    assert result["adaptok_budget"]["qp_candidates"] == (1, 2, 3, 4, 5, 6, 7)
    assert not result["adaptok"]["qp_candidates"]
