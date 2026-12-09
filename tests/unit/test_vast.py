"""Launcher safety with a fake `vastai` CLI: no network, no money."""

import pytest

from decklight.infra import vast

PRIVATE = "lab"  # the checkout's private tree: a root artifact dir, excluded only at the root


class FakeVast:
    def __init__(self, ready_ok=(False, True)):
        self.calls, self.instances, self.ready = [], {}, list(ready_ok)
        self.next_id = 100

    def __call__(self, *args, raw=True, timeout=120):
        self.calls.append(args)
        match args[:2]:
            case ("show", "user"):
                return {"credit": 5.0}
            case ("show", "instances"):
                return [{"id": i, "label": lab} for i, lab in self.instances.items()]
            case ("search", "offers"):
                return [
                    {"id": 1, "machine_id": 11, "dph_total": 0.05},
                    {"id": 2, "machine_id": 22, "dph_total": 0.06},
                ]
            case ("create", "instance"):
                self.next_id += 1
                self.instances[self.next_id] = args[args.index("--label") + 1]
                return {"new_contract": self.next_id}
            case ("destroy", "instance"):
                assert "-y" in args, "destroy without -y silently aborts"
                self.instances.pop(int(args[2]), None)
                return ""
        raise AssertionError(args)


@pytest.fixture
def fake(monkeypatch, tmp_path):
    f = FakeVast()
    monkeypatch.setattr(vast, "cli", f)
    monkeypatch.setattr(vast, "LEDGER", tmp_path / "ledger.jsonl")
    monkeypatch.setattr(vast, "BAD_MACHINES", tmp_path / "bad.json")
    monkeypatch.setattr(vast, "ROOT", tmp_path)
    monkeypatch.setattr(vast, "ALLOWED_FILE", tmp_path / "allowed.txt")
    monkeypatch.setattr(vast.time, "sleep", lambda s: None)
    return f


def test_failed_host_is_replaced_and_everything_destroyed(fake, monkeypatch):
    def wait_ready(iid, timeout_s=900):
        if not fake.ready.pop(0):
            raise vast.HostFailed("broken GPU")
        raise RuntimeError("ssh died")  # second host: fail later in the job

    monkeypatch.setattr(vast, "wait_ready", wait_ready)
    with pytest.raises(RuntimeError, match="ssh died"):
        vast.run_job(vast.JobSpec("t", "true"))
    created = [c for c in fake.calls if c[:2] == ("create", "instance")]
    assert [c[2] for c in created] == ["1", "2"]  # second attempt avoided machine 11
    assert fake.instances == {}  # both destroyed
    assert (vast.LEDGER).read_text().count("\n") == 1


def test_refuses_when_worst_case_exceeds_credit(fake):
    with pytest.raises(vast.VastError, match="worst-case"):
        vast.run_job(vast.JobSpec("t", "true", hours_cap=200))
    assert not [c for c in fake.calls if c[:2] == ("create", "instance")]


def test_ssh_target_prefers_direct():
    direct = {
        "public_ipaddr": "1.2.3.4",
        "ports": {"22/tcp": [{"HostPort": "51234"}]},
        "ssh_host": "ssh9.vast.ai",
        "ssh_port": "12345",
    }
    assert vast._ssh_target(direct) == ("1.2.3.4", 51234)
    proxy = {"ssh_host": "ssh9.vast.ai", "ssh_port": "12345"}
    assert vast._ssh_target(proxy) == ("ssh9.vast.ai", 12345)


class FakeSSH:
    """Fake subprocess.run for relay tests: serves cat <rdir>/<file> from a dict."""

    def __init__(self, files):
        self.files = files

    def __call__(self, cmd, **kwargs):
        class Out:
            pass

        out = Out()
        last = cmd[-1]  # "awk '...' <rdir>/<filename> <rdir>/*/<filename> 2>/dev/null"
        name = "ALERT" if "/ALERT " in last or last.rstrip().endswith("/ALERT") else (
            "PROGRESS" if "/PROGRESS" in last else last.split("/")[-1].split()[0]
        )
        out.stdout = "".join(f"runs/t/{name}\t{x}\n" for x in self.files.get(name, "").splitlines())
        out.returncode = 0
        return out


def test_relay_alerts_prefix_and_incremental(tmp_path, monkeypatch):

    log = tmp_path / "launcher.log"
    log.write_text("")
    fake = FakeSSH({"ALERT": "boom 1\nALERT boom 2\n"})
    monkeypatch.setattr(vast.subprocess, "run", fake)
    seen = vast.relay_alerts("h", 22, "runs/t", log, {})
    assert seen == {"runs/t/ALERT": 2}
    assert log.read_text().splitlines() == ["ALERT boom 1", "ALERT boom 2"]
    fake.files["ALERT"] += "boom 3\n"
    seen = vast.relay_alerts("h", 22, "runs/t", log, seen)
    assert seen == {"runs/t/ALERT": 3}
    assert log.read_text().splitlines()[-1] == "ALERT boom 3"


def test_relay_progress_prefixed_and_missing_is_normal(tmp_path, monkeypatch):
    log = tmp_path / "launcher.log"
    log.write_text("")
    fake = FakeSSH({"PROGRESS": "[eval it 10] wr 0.6\n[eval it 20] wr 0.7\n"})
    monkeypatch.setattr(vast.subprocess, "run", fake)
    seen = vast.relay_alerts("h", 22, "runs/t", log, {}, "PROGRESS", "PROGRESS ")
    assert seen == {"runs/t/PROGRESS": 2}
    assert log.read_text().splitlines() == [
        "PROGRESS [eval it 10] wr 0.6",
        "PROGRESS [eval it 20] wr 0.7",
    ]
    # missing file is normal (other job types): no error, seen unchanged
    fake.files.pop("PROGRESS")
    seen2 = vast.relay_alerts("h", 22, "runs/t", log, seen, "PROGRESS", "PROGRESS ")
    assert seen2 == seen
    assert log.read_text().splitlines() == [
        "PROGRESS [eval it 10] wr 0.6",
        "PROGRESS [eval it 20] wr 0.7",
    ]


def test_offer_worst_cost_numbers():
    o = {"dph_total": 0.10, "inet_down_cost": 0.039}
    assert vast.offer_worst_cost(o, 0.5) == pytest.approx(0.10 * 0.75 + 0.039 * vast.SETUP_DOWN_GB * 1.5)
    assert vast.offer_worst_cost({"dph_total": 0.10}, 0.5) == pytest.approx(0.10 * 0.75)
    assert vast.offer_worst_cost({"dph_total": 0.10, "inet_down_cost": None}, 0.5) == pytest.approx(0.10 * 0.75)


def test_rentable_offer_refuses_on_bandwidth(fake, monkeypatch):
    offer = {"id": 9, "machine_id": 99, "dph_total": 0.10, "inet_down_cost": 0.039}
    monkeypatch.setattr(vast, "credit", lambda: 0.40)
    monkeypatch.setattr(vast, "find_offer", lambda *a, **k: offer)
    monkeypatch.setattr(vast, "cli", fake)  # create must never be reached
    spec = vast.JobSpec("t", "true", hours_cap=0.5)
    # dph-only worst ($X) would pass credit - reserve ($X), full worst (~$X) must refuse
    with pytest.raises(vast.VastError, match=r"dph \$.*\+ bandwidth \$"):
        vast._rentable_offer(spec, set())
    assert not [c for c in fake.calls if c[:2] == ("create", "instance")]


def test_find_offer_prefers_cheap_bandwidth_over_cheap_dph(fake, monkeypatch):
    offers = [
        {"id": 1, "machine_id": 11, "dph_total": 0.10, "inet_down_cost": 0.039},
        {"id": 2, "machine_id": 22, "dph_total": 0.12, "inet_down_cost": 0.0},
    ]
    monkeypatch.setattr(vast, "cli", lambda *a, **k: offers)
    spec = vast.JobSpec("t", "true", hours_cap=2.75, max_inet_down_cost=0.05)
    assert vast.find_offer(spec)["id"] == 2


def test_find_offer_filters_above_max_inet_cost(fake, monkeypatch):
    offers = [
        {"id": 1, "machine_id": 11, "dph_total": 0.05, "inet_down_cost": 0.039},
        {"id": 2, "machine_id": 22, "dph_total": 0.06, "inet_down_cost": 0.01},
    ]
    monkeypatch.setattr(vast, "cli", lambda *a, **k: offers)
    spec = vast.JobSpec("t", "true")  # default max_inet_down_cost=0.02
    assert vast.find_offer(spec)["id"] == 2
    monkeypatch.setattr(vast, "cli", lambda *a, **k: [offers[0]])
    with pytest.raises(vast.VastError, match="no offer matches"):
        vast.find_offer(spec)


def test_relay_counts_each_file(tmp_path, monkeypatch):
    """A subdir's PROGRESS growing alongside the top one: each new line relayed once (concession-20261119-2359 re-sent
    the subdir's last line 19 times and dropped the top file's GATE lines)."""
    import subprocess

    files = {"runs/t/PROGRESS": ["a1"], "runs/t/sh/PROGRESS": ["u1", "u2"]}
    monkeypatch.setattr(vast.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(
        a, 0, stdout="".join(f"{p}\t{x}\n" for p, xs in files.items() for x in xs), stderr=""))  # fmt: skip
    log = tmp_path / "launcher.log"
    seen = vast.relay_alerts("h", 22, "runs/t", log, {}, "PROGRESS", "PROGRESS ")
    files["runs/t/PROGRESS"].append("a2 shards done")
    seen = vast.relay_alerts("h", 22, "runs/t", log, seen, "PROGRESS", "PROGRESS ")
    del files["runs/t/sh/PROGRESS"]  # the job deletes its shard dir
    files["runs/t/PROGRESS"].append("a3 GATE")
    vast.relay_alerts("h", 22, "runs/t", log, seen, "PROGRESS", "PROGRESS ")
    assert log.read_text().splitlines() == [f"PROGRESS {x}" for x in ("a1", "u1", "u2", "a2 shards done", "a3 GATE")]


def test_nproc_cap_wrapper_caps_at_rented_cores(tmp_path):
    import subprocess

    from decklight.infra.vast import nproc_cap

    assert nproc_cap({}) == "" and nproc_cap(None) == ""
    out = subprocess.run(["bash", "-c", f"export PATH=$HOME/.local/bin:$PATH && {nproc_cap({'cpu_cores_effective': 1.0})}nproc"],
                         env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True, check=True)  # fmt: skip
    assert out.stdout.strip() == "1"


def test_a_named_lab_path_drops_its_exclude_and_the_default_ships_no_root_lab(tmp_path):
    """The code tarball never ships the root private tree, but a job that names a path in it asked for it (§7.2)."""
    assert "lab" in vast.ROOT_EXCLUDES
    assert "lab" not in [e for e in vast.EXCLUDES if e not in vast.ROOT_EXCLUDES]  # root-only since 1d
    named, private = vast.code_tar_args((f"{PRIVATE}/scripts/mycard/x.py",), root=tmp_path)
    assert "--exclude=lab" not in named, named
    assert f"{PRIVATE}/scripts/mycard/x.py" in named
    assert private == [f"{PRIVATE}/scripts/mycard/x.py"]  # push_code logs this as `PROGRESS private-code <path>`
    assert f"--exclude={vast.EXCLUDES[0]}" in named  # every other exclude still applies

    default, private = vast.code_tar_args((".",), root=tmp_path)
    assert "--exclude=lab" in default and "--exclude=./lab" in default and private == []

    covering, private = vast.code_tar_args((PRIVATE, "src"), root=tmp_path)
    assert "--exclude=lab" not in covering and private == ["lab"]


def test_the_root_only_excludes_are_anchored_and_a_named_scripts_data_path_ships(tmp_path):
    """`data`/`runs` and the private tree are the checkout's own artifact dirs; a nested `scripts/data` or private dir is code (§7.2)."""
    import subprocess

    for rel in ("data/x.bin", "runs/y.json", "scripts/data/mycard/adapter.py", f"{PRIVATE}/private.py",
                f"nested/{PRIVATE}/keep.py", "src/target/t.o"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(b"x")
    command, private = vast.code_tar_command(("scripts/data/mycard/adapter.py", "src"), root=tmp_path)
    assert private == []
    members = subprocess.run(f"{command} | tar tzf -", shell=True, capture_output=True, text=True, check=True)
    found = set(members.stdout.split())
    assert "scripts/data/mycard/adapter.py" in found  # nested `data` is not the repo's data dir
    assert "src/target/t.o" not in found  # a nested build dir is still excluded
    default, _ = vast.code_tar_command((".",), root=tmp_path)
    default_members = subprocess.run(f"{default} | tar tzf -", shell=True, capture_output=True, text=True, check=True)
    default_found = set(default_members.stdout.split())
    assert not any(m.startswith(("./data/", "./runs/", f"./{PRIVATE}/", "./src/target/")) for m in default_found)
    assert f"./nested/{PRIVATE}/keep.py" in default_found  # root-only: a nested private directory ships
