from adaptivetokstream.cli import configuration, execute, parser


def test_relative_trace_is_resolved_before_subprocess_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = parser()
    args = p.parse_args(["simulate", "--trace", "trace.txt", "--output", "out"])
    assert configuration(args).network.trace_path == tmp_path / "trace.txt"


def test_registry_cli_without_model_dependencies():
    result = execute(parser().parse_args(["list-backends"]))
    assert len(result) == 5 and not result["adaptok"]["qp_candidates"]
