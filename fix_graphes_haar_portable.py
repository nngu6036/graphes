"""Repair the GraphES Haar dispatcher from the repository root. Preview by default."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
from contextlib import ExitStack

def lock_seed(stack, folder):
    """Lock the seed until the repair finishes. Use the sampler's flock on Linux."""
    path = folder.parent / ("." + folder.name + ".lock")
    lock = stack.enter_context(path.open("a+b"))
    try:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            def unlock():
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            stack.callback(unlock)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        raise SystemExit(f"Cannot lock {path}. Stop active Haar jobs and retry. {exc}") from exc


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--apply", action="store_true")
parser.add_argument("--verify", action="store_true", help="Check all 20 corrected branches after sampling")
parser.add_argument("--code-only", action="store_true", help="Patch only the Python runner, without reading or moving any outputs")
args = parser.parse_args()
if args.verify and (args.apply or args.code_only):
    parser.error("--verify must be used alone")
root = Path.cwd()
script = root / "scripts/run_grapher_sampling_ablation.py"
base = root / "outputs/ablations/grapher_missing/donors_v1"
old = b'if args.study in ("donor_random","donor_guided","basis_haar"):'
new = b'if args.study in ("donor_random","donor_guided"):'
tail = b'\n        return [dict(name="B_"+args.study, control=args.study)]'
if not script.is_file():
    parser.error("Run from the GraphES repository root containing scripts/run_grapher_sampling_ablation.py")
raw = script.read_bytes()
line = b'\r\n' if b'\r\n' in raw else b'\n'
tail = tail.replace(b'\n',line)
if raw.count(old+tail)+raw.count(new+tail)!=1:
    raise SystemExit("Unknown dispatcher. Refusing to edit.")
fixed = raw.replace(old+tail,new+tail)
compile(fixed,str(script),"exec")
def read(path):
    return json.loads(path.read_text())
def require(ok,msg):
    if not ok:
        raise SystemExit(msg)
with ExitStack() as stack:
    pending = []
    for ds in (() if args.code_only else ("community_small","ego_small")):
        for seed in range(41,46):
            folder = base/ds/"basis_haar"/f"seed_{seed}_n_1024"
            if args.verify:
                for tag in ("B_haar_T","B_haar_TR"):
                    branch=folder/tag
                    m=read(branch/"manifest.json")
                    require(m["parameters"]["control"]=="haar" and m["generation_seed"]==seed
                            and m["status"]=="complete" and m["completed_count"]==1024, str(branch))
                    rows=read(branch/"diagnostics.json")["per_graph"]
                    require(len(rows)==1024, str(branch))
                    for i,row in enumerate(rows):
                        d=row.get("basis_perturbation") or {}
                        require(row["sample_id"]==f"{seed}:{i}" and d.get("haar_resampled") is True
                                and d["orthogonality_error_after"]<1e-4 and d["zero_mode_error_after"]<1e-4,
                                f"Unverified Haar sample {branch} #{i}")
                    print(ds,seed,tag,"1024 verified")
                continue
            if not folder.exists():
                print(ds,seed,"No previous Haar run")
                continue
            require(not folder.is_symlink() and base.resolve() in folder.resolve().parents,str(folder))
            if args.apply:
                lock_seed(stack, folder)
            intent=read(folder/"sampling_ablation_intent.json")
            require(intent["study"]=="basis_haar",str(folder))
            if intent["arms"]==[{"name":"B_haar","control":"haar"}]:
                print(ds,seed,"Already corrected, retaining")
                continue
            require(intent["arms"]==[{"name":"B_basis_haar","control":"basis_haar"}]
                    and not any(folder.glob("B_haar_*")),f"Unrecognized or mixed results at {folder}")
            pending.append(folder)
            print(ds,seed,"Incorrect Haar control confirmed, archive planned")
    if args.verify:
        raise SystemExit(0)
    print("Dispatcher change needed:",fixed!=raw,"Old seed directories to archive:",len(pending))
    if not args.apply:
        print("Preview only. Run with --apply to repair.")
        raise SystemExit(0)
    if pending or fixed!=raw:
        backup=Path(tempfile.mkdtemp(prefix="haar_backup_",dir=root))
        print("Backup:",backup,flush=True)
        if fixed!=raw:
            shutil.copy2(script,backup/script.name)
            with tempfile.TemporaryDirectory(dir=script.parent) as tmp:
                staged=Path(tmp)/script.name
                staged.write_bytes(fixed)
                shutil.copymode(script,staged)
                require(script.read_bytes()==raw,"Runner changed during repair")
                os.replace(staged,script)
        for folder in pending:
            dest=backup/folder.relative_to(base)
            dest.parent.mkdir(parents=True,exist_ok=True)
            folder.rename(dest)
    if args.code_only:
        print("Dispatcher corrected. No outputs touched. Run --apply on the Linux experiment host before sampling.")
    else:
        print("Repair complete. Run the donor experiment from the Linux checkout.")
