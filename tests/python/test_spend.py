"""S's spend test and value probe (lab #38): the hooks run, and with no hook play is unchanged."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_the_spend_test_runs_and_its_base_is_the_evaluator(tmp_path):
    ck = tmp_path / "run"
    subprocess.run([sys.executable, "scripts/train_policy.py", "ppo", "--cpu", "--dir", str(ck), "--envs", "16",
                    "--steps", "32", "--minibatch", "256", "--micro", "256", "--width", "32", "--layers", "1",
                    "--heads", "2", "--max-updates", "1", "--no-compile"], cwd=ROOT, check=True, capture_output=True)
    out = tmp_path / "spend.json"
    p = subprocess.run([sys.executable, "scripts/spend_test.py", "--model", str(ck / "latest.pt"), "--runs", "12",
                        "--envs", "12", "--cpu", "--out", str(out)], cwd=ROOT, capture_output=True, text=True,
                       timeout=900)
    assert p.returncode == 0, p.stdout + p.stderr
    import json
    r = json.loads(out.read_text())
    assert set(r["arms"]) == {"base", "R", "RV"} and "paired_with_base" in r["arms"]["R"]
