"""STUDENT SELF-CHECK (format only). Usage:
  python check_submission.py team        T_<leaderID>.zip  <your_CairoGo_pack_folder>
  python check_submission.py individual  I_<yourID>.zip
Prints OK or the exact problems. Fix them before uploading to Classroom. V3 also checks the required service/dashboard structure."""
import sys, os, re, json, zipfile, io, csv, math
def last4(i): return int(str(i)[-4:])
def version_of(i): return last4(i) % 25
def scenario_of(i): return last4(i) % 6
def slice_of(i): return (last4(i) // 6) % 4
REQ = {"results.json", "holdout_predictions.csv", "segments.csv", "team.csv", "README.md", "predict.py", "decisions.csv", "policy.py", "DECISION_RULES.json", "customer_history.csv", "team_analysis.ipynb"}
KEYS = ["team_id", "version", "self_reported_holdout_recall", "join", "shift", "leakage", "mnar", "confounding", "validation", "knn_scaling", "investigation", "local_k", "segment_interpretations", "review_disagreements", "nn_scaling", "nn_decision", "segmentation", "decision"]
DEC_COLS = ["trip_id", "action", "p_fail", "completed_trips", "est_loss", "est_benefit"]
ACTIONS = {"NO_ACTION": 0, "CONTACT_CUSTOMER": 5, "REASSIGN_DRIVER": 15, "OFFER_INCENTIVE": 30}
def read_csv_text(txt, what, bad):
    try: return list(csv.DictReader(io.StringIO(txt.decode("utf-8-sig"))))
    except Exception as e: bad.append(f"{what} cannot be read as CSV ({type(e).__name__})"); return None
SUPPORTED = {"fastapi": "0.128.2", "uvicorn": "0.48.0", "numpy": "2.3.5", "pandas": "2.2.3", "scipy": "1.17.0", "scikit-learn": "1.8.0", "joblib": "1.5.3"}
def dockerfile_problems(text):
    """The Dockerfile may use only the small starter instruction set (shared by this checker and the staff grader)."""
    bad = []; lines = []; cur = ""
    for raw in text.replace("\r", "").split("\n"):
        l = raw.strip()
        if not l or l.startswith("#"): continue
        if l.endswith("\\"): cur += l[:-1] + " "; continue
        lines.append((cur + l).strip()); cur = ""
    if cur: lines.append(cur.strip())
    if not lines or not re.fullmatch(r"(?i)FROM\s+python:3\.13-slim", lines[0]): bad.append("first instruction must be exactly: FROM python:3.13-slim")
    if any(re.match(r"(?i)FROM\b", l) for l in lines[1:]): bad.append("only one FROM line is allowed")
    for l in lines[1:]:
        op = l.split()[0].upper()
        if op in ("WORKDIR", "EXPOSE", "ENV", "USER"): continue
        if op == "COPY":
            if "--from" in l.lower() or "http" in l.lower(): bad.append(f"COPY may only copy files from your submission: {l[:60]}")
            continue
        if op == "RUN":
            if not re.fullmatch(r"(?i)RUN\s+(python\s+-m\s+)?pip\s+install(\s+--no-cache-dir)?\s+-r\s+\S+(\s+--no-cache-dir)?", l):
                bad.append(f"RUN may only be 'pip install --no-cache-dir -r <requirements file>': {l[:60]}")
            continue
        if op in ("CMD", "ENTRYPOINT"):
            if "uvicorn" not in l or "service.app:app" not in l: bad.append("CMD must start uvicorn with service.app:app")
            continue
        bad.append(f"instruction not allowed in this project: {op}")
    if not any(l.split()[0].upper() in ("CMD", "ENTRYPOINT") for l in lines): bad.append("CMD is missing")
    return bad
def requirements_problems(text):
    bad = []; got = {}
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        if not line: continue
        m = re.fullmatch(r"([A-Za-z0-9_.\-\[\]]+)\s*==\s*([0-9][0-9A-Za-z.]*)", line)
        if not m: bad.append(f"pin every package with == (got '{line[:40]}')"); continue
        name = re.sub(r"\[.*\]", "", m.group(1)).lower().replace("_", "-"); got[name] = m.group(2)
    for n, ver in got.items():
        if n not in SUPPORTED: bad.append(f"package not allowed for the service: {n}")
        elif ver != SUPPORTED[n]: bad.append(f"{n} must be =={SUPPORTED[n]} (the supported grader environment), not =={ver}")
    if "scikit-learn" not in got: bad.append("scikit-learn==1.8.0 must be listed")
    return bad
def decision_problems(z, get, getpath, res, pack):
    """V4 decision-layer format and rule checks (never answer correctness)."""
    bad = []
    try:
        rules = json.loads(get("DECISION_RULES.json").decode("utf-8-sig"))
        if {a: v["cost"] for a, v in rules.get("actions", {}).items()} != ACTIONS or rules.get("budget_per_request") != 3.0 or rules.get("capacity_share") != 0.15:
            bad.append("DECISION_RULES.json must be the unchanged copy from the common zip")
    except Exception: bad.append("DECISION_RULES.json is not valid JSON")
    rows = read_csv_text(get("decisions.csv"), "decisions.csv", bad)
    if rows is not None:
        if not rows or list(rows[0].keys()) != DEC_COLS: bad.append("decisions.csv columns must be exactly: " + ",".join(DEC_COLS))
        else:
            ids = [r["trip_id"] for r in rows]; n = len(rows)
            if len(set(ids)) != n: bad.append("decisions.csv has duplicate trip_id values")
            hp = os.path.join(pack, "holdout_inputs.csv")
            if os.path.exists(hp):
                H = {r["trip_id"]: r for r in csv.DictReader(open(hp, encoding="utf-8-sig"))}
                if set(ids) != set(H): bad.append("decisions.csv trip_ids must be exactly the trip_ids in holdout_inputs.csv")
                else:
                    acts = [r["action"] for r in rows]
                    if any(a not in ACTIONS for a in acts): bad.append("decisions.csv action must be one of " + ", ".join(ACTIONS))
                    else:
                        cap = int(math.floor(0.15 * n + 1e-9)); used = sum(a != "NO_ACTION" for a in acts); cost = sum(ACTIONS[a] for a in acts)
                        if used > cap: bad.append(f"decisions.csv uses {used} actions; the capacity is {cap} (15% of {n})")
                        if cost > 3.0 * n + 1e-9: bad.append(f"decisions.csv costs {cost} EGP; the budget is {3.0 * n:.0f} EGP")
                        def eta_ok(t):
                            try: return float(H[t]["eta_estimate_min"]) > 5
                            except Exception: return False
                        if any(r["action"] == "REASSIGN_DRIVER" and not eta_ok(r["trip_id"]) for r in rows): bad.append("REASSIGN_DRIVER used where eta_estimate_min is missing or <= 5")
            try:
                if any(not math.isfinite(float(r[c])) for r in rows for c in ("p_fail", "est_loss", "est_benefit")): bad.append("decisions.csv numbers must be finite")
            except Exception: bad.append("decisions.csv p_fail, est_loss, est_benefit must be numeric")
    if b"--predictions" not in get("policy.py"): bad.append("policy.py must accept --input --predictions --output (see DECISION_NOTES.md)")
    h = read_csv_text(get("customer_history.csv"), "customer_history.csv", bad)
    if h is not None and (not h or set(h[0]) != {"customer_id", "completed_trips"}): bad.append("customer_history.csv columns must be exactly: customer_id,completed_trips")
    try: json.loads(getpath("dashboard/summary.json").decode("utf-8-sig"))
    except Exception: bad.append("dashboard/summary.json is not valid JSON (policy.py --summary writes it)")
    db = res.get("decision") if isinstance(res, dict) else None
    if not isinstance(db, dict): bad.append("results.json decision block missing"); return bad
    for k in ("public_holdout", "segments_analysis", "calibration", "uncertainty", "error_by_group"):
        if not isinstance(db.get(k), dict): bad.append(f"results.json decision.{k} missing (see RESULTS_SCHEMA.md)")
    eb = (db.get("public_holdout") or {}).get("est_benefit")
    if not isinstance(eb, dict) or set(eb) != {"no_action", "top_risk_contact", "cost_aware", "proposed"}: bad.append("decision.public_holdout.est_benefit needs no_action, top_risk_contact, cost_aware, proposed")
    sa = db.get("segments_analysis") or {}
    if sa.get("claim") not in ("helps", "no_difference", "hurts"): bad.append("decision.segments_analysis.claim must be helps, no_difference or hurts")
    if not isinstance(sa.get("segment_table"), list) or not sa.get("segment_table"): bad.append("decision.segments_analysis.segment_table must be a list (one row per cluster, -1 = customer not in segments.csv)")
    sg = res.get("segmentation")
    if not isinstance(sg, dict) or not {"method", "k", "features", "scaled", "silhouette", "stability_ari", "stability_method"} <= set(sg): bad.append("results.json segmentation needs method, k, features, scaled, silhouette, stability_ari, stability_method")
    return bad
def team(zpath, pack):
    WARN.clear(); bad = []; name = os.path.basename(zpath); m = re.fullmatch(r"T_(\d{8})\.zip", name)
    if not m: return ["file name must be T_<8-digit leader ID>.zip, e.g. T_20231234.zip"]
    lid = m.group(1)
    if not os.path.isfile(zpath): return [f"file not found: {zpath}"]
    try: z = zipfile.ZipFile(zpath); z.testzip()
    except Exception: return ["the file is not a valid ZIP archive (corrupt or not a zip)"]
    znames = [n.replace("\\", "/") for n in z.namelist() if not n.endswith("/")]
    names = {n.split("/")[-1] for n in znames}
    for r in sorted(REQ - names): bad.append(f"missing required file: {r}")
    for r in sorted(REQ):
        if r in names and r not in znames: bad.append(f"{r} must be at the ZIP root (no enclosing project folder)")
    def has_path(suffix): return any(n == suffix or n.endswith("/" + suffix) for n in znames)
    for r in ["service/app.py", "service/Dockerfile", "service/requirements.txt", "service/test_request.py", "service/README_SERVICE.md", "dashboard/dashboard.png", "dashboard/summary.json"]:
        if not has_path(r): bad.append(f"missing required team artifact: {r}")
        elif r not in znames: bad.append(f"{r} must be at the ZIP root path, not inside an enclosing folder")
    if not ("dashboard/app.py" in znames or "dashboard/index.html" in znames):
        bad.append("dashboard must contain dashboard/app.py (Streamlit/Gradio) or dashboard/index.html (static HTML)")
    if bad: return bad
    def get(n):
        try: return z.read([x for x in z.namelist() if x.split("/")[-1] == n and not x.endswith("/")][0])
        except Exception: bad.append(f"cannot read {n} inside the zip"); return b""
    def getpath(suffix):
        try:
            x = next(x for x in z.namelist() if not x.endswith("/") and (x.replace("\\", "/") == suffix or x.replace("\\", "/").endswith("/" + suffix)))
            return z.read(x)
        except Exception:
            bad.append(f"cannot read {suffix} inside the zip"); return b""
    try: res = json.loads(get("results.json").decode("utf-8-sig"))
    except Exception as e: return bad + [f"results.json is not valid JSON ({type(e).__name__})"]
    if not isinstance(res, dict): return bad + ["results.json must contain a JSON object {...}"]
    for k in KEYS:
        if k not in res: bad.append(f"results.json missing key: {k}")
    if str(res.get("team_id")) != lid: bad.append("results.json team_id must equal the leader ID")
    if res.get("version") != version_of(lid): bad.append(f"results.json version must be {version_of(lid)} (last four digits of the leader ID, mod 25)")
    pv = os.path.join(pack, "PACK_VERSION.json")
    if os.path.exists(pv):
        try:
            if json.load(open(pv))["version"] != version_of(lid): bad.append("your pack folder is NOT the version assigned to your leader ID")
        except Exception: bad.append("PACK_VERSION.json in your pack folder is damaged: download the pack again")
    else: bad.append("pack folder not found or PACK_VERSION.json missing: pass your unzipped pack folder as the 3rd argument")
    rows = read_csv_text(get("holdout_predictions.csv"), "holdout_predictions.csv", bad)
    if rows is not None:
        if not rows or set(rows[0]) != {"trip_id", "p_fail"}: bad.append("holdout_predictions.csv columns must be exactly: trip_id,p_fail")
        else:
            ids = [r["trip_id"] for r in rows]
            if len(set(ids)) != len(ids): bad.append("holdout_predictions.csv has duplicate trip_id values (each trip exactly once)")
            hp = os.path.join(pack, "holdout_inputs.csv")
            if os.path.exists(hp):
                exp = [r["trip_id"] for r in csv.DictReader(open(hp, encoding="utf-8-sig"))]
                if set(ids) != set(exp): bad.append(f"holdout_predictions.csv trip_ids must be exactly the {len(exp)} trip_ids in holdout_inputs.csv ({len(set(exp)-set(ids))} missing, {len(set(ids)-set(exp))} unknown)")
            try:
                v = [float(r["p_fail"]) for r in rows]
                if any(math.isnan(x) or math.isinf(x) for x in v): bad.append("p_fail contains NaN or infinity")
                elif not all(0 <= x <= 1 for x in v): bad.append("p_fail must be between 0 and 1")
            except Exception: bad.append("p_fail must be numeric in every row")
    seg = read_csv_text(get("segments.csv"), "segments.csv", bad)
    if seg is not None:
        if not seg or set(seg[0]) != {"customer_id", "cluster"}: bad.append("segments.csv columns must be exactly: customer_id,cluster")
        elif any(not re.fullmatch(r"-?\d+", str(r["cluster"]).strip()) for r in seg): bad.append("segments.csv cluster must be an integer label in every row")
        else:
            sids = [r["customer_id"] for r in seg]; tp = os.path.join(pack, "trips.csv")
            if len(set(sids)) != len(sids): bad.append("segments.csv has duplicate customer_id values")
            if os.path.exists(tp):
                need = {r["customer_id"] for r in csv.DictReader(open(tp, encoding="utf-8-sig"))}
                if set(sids) != need: bad.append(f"segments.csv must contain exactly the customers that appear in trips.csv ({len(need - set(sids))} missing, {len(set(sids) - need)} unknown)")
    tm = read_csv_text(get("team.csv"), "team.csv", bad)
    if tm is not None:
        if not tm or "student_id" not in tm[0]: bad.append("team.csv needs a student_id column (leader first)")
        else:
            ids = [str(r["student_id"]).strip() for r in tm]
            if ids[0] != lid: bad.append("first row of team.csv must be the leader (ID must match the zip name)")
            if not 4 <= len(ids) <= 5: bad.append(f"team.csv has {len(ids)} students; exactly 4 or 5 are required. A team of 6 is not accepted. Contact your TA to correct the roster before submission")
            if len(set(ids)) != len(ids): bad.append("team.csv has duplicate student IDs")
            if any(not re.fullmatch(r"\d{8}", i) for i in ids): bad.append("every student ID in team.csv must be exactly 8 digits")
    # Team analysis notebook is required as audit evidence, but is NOT given a separate mark.
    try:
        notebook = json.loads(get("team_analysis.ipynb").decode("utf-8-sig"))
        cells = notebook.get("cells", [])
        if notebook.get("nbformat") != 4 or not isinstance(cells, list) or not any(
                isinstance(c, dict) and c.get("cell_type") == "code" and bool(str(c.get("source", "")).strip())
                for c in cells):
            bad.append("team_analysis.ipynb must be a valid Jupyter notebook with actual analysis code (external .py modules allowed)")
    except (ValueError, UnicodeError, AttributeError, TypeError):
        bad.append("team_analysis.ipynb is not valid Jupyter Notebook JSON")
    if b"--input" not in get("predict.py"): bad.append("predict.py must accept --input and --output")
    si = res.get("segment_interpretations")
    if not isinstance(si, dict) or not si or any(len(str(v).split()) < 8 for v in si.values()): bad.append("segment_interpretations must be a dict: cluster -> a sentence of at least 8 words, for every cluster")
    rd = res.get("review_disagreements")
    if not isinstance(rd, list) or len(rd) < 5 or any(not isinstance(x, dict) or not {"review_id", "nb_pred", "svm_pred", "why"} <= set(x) for x in rd): bad.append("review_disagreements must be a list of at least 5 items with review_id, nb_pred, svm_pred, why")
    elif any(str(x["nb_pred"]).strip().lower() == str(x["svm_pred"]).strip().lower() or len(str(x["why"]).split()) < 8 for x in rd): bad.append("review_disagreements: each item must be a real disagreement (nb_pred != svm_pred) with a why of at least 8 words")
    if not isinstance(res.get("validation"), dict) or not isinstance(res["validation"].get("nn"), dict): bad.append("results.json validation.nn is missing (neural network comparison)")
    if res.get("nn_decision") not in ("deploy", "do_not_deploy"): bad.append("nn_decision must be deploy or do_not_deploy")
    lk = res.get("local_k", {})
    if not isinstance(lk, dict) or not isinstance(lk.get("failure_reasons"), list) or len(lk.get("failure_reasons", [])) < 3: bad.append("local_k.failure_reasons must list a reason for each of 3 failure cases")
    if b"http" not in get("README.md"): bad.append("README.md must contain your repository link")
    bad += decision_problems(z, get, getpath, res, pack)
    app = getpath("service/app.py").decode("utf-8", "ignore")
    if "FastAPI" not in app or "/health" not in app or "/predict" not in app or "/decide" not in app:
        bad.append("service/app.py must define a FastAPI app with /health, /predict and /decide")
    df = getpath("service/Dockerfile").decode("utf-8", "ignore")
    bad += ["service/Dockerfile: " + x for x in dockerfile_problems(df)]
    reqtxt = getpath("service/requirements.txt").decode("utf-8", "ignore")
    bad += ["service/requirements.txt: " + x for x in requirements_problems(reqtxt)]
    png = getpath("dashboard/dashboard.png")
    if png and not png.startswith(b"\x89PNG\r\n\x1a\n"):
        bad.append("dashboard/dashboard.png is not a valid PNG file")
    return bad
FOUND_KEYS = ["n_duplicates", "n_impossible_hours", "rating_missing_share", "churn_rate", "rmse_normal_eq", "rmse_gd", "mae_linreg", "r2_linreg", "auc_logistic", "logloss_logistic",
              "precision_logistic", "recall_logistic", "best_threshold_f1", "best_k", "knn_scaling_helps", "auc_nb", "best_depth", "auc_tree", "svm_best_C", "svm_best_gamma", "auc_svm",
              "scratch_train_cross_entropy", "auc_mlp_telemetry", "nn_best_on_telemetry", "unscaled_nn_drop_over_0.1", "auc_mlp_drivers", "nn_beats_tree_on_drivers", "big_nn_overfits",
              "small_nn_generalises_better", "best_k_silhouette", "ari_kmeans_vs_agglomerative"]
def individual(zpath):
    name = os.path.basename(zpath); m = re.fullmatch(r"I_(\d{8})\.zip", name)
    if not m: return ["file name must be I_<your 8-digit ID>.zip, e.g. I_20231234.zip"]
    sid = m.group(1)
    if not os.path.isfile(zpath): return [f"file not found: {zpath}"]
    try: z = zipfile.ZipFile(zpath); z.testzip()
    except Exception: return ["the file is not a valid ZIP archive (corrupt or not a zip)"]
    names = {n.split("/")[-1]: n for n in z.namelist() if not n.endswith("/")}; bad = []
    for r in ("foundation.ipynb", "foundation_answers.json", "memo.yaml"):
        if r not in names: bad.append(f"missing required file: {r}")
        elif names[r] != r: bad.append(f"{r} must be at the ZIP root")
    if bad: return bad
    try: nb = json.loads(z.read(names["foundation.ipynb"]).decode("utf-8-sig")); assert "cells" in nb
    except Exception: bad.append("foundation.ipynb is not a valid notebook")
    try:
        fa = json.loads(z.read(names["foundation_answers.json"]).decode("utf-8-sig")); assert isinstance(fa, dict)
        if str(fa.get("student_id")) != sid: bad.append("foundation_answers.json student_id must equal your ID (the zip name)")
        if fa.get("version") != version_of(sid): bad.append(f"foundation_answers.json version must be {version_of(sid)} (last four digits of your ID, mod 25)")
        ans = fa.get("answers")
        if not isinstance(ans, dict): bad.append("foundation_answers.json must contain an 'answers' object (run the last cell of the notebook)")
        else:
            miss = [k for k in FOUND_KEYS if ans.get(k) is None]
            if miss: bad.append(f"{len(miss)} Part 0 answers missing or None, e.g. {miss[:4]}")
    except Exception: bad.append("foundation_answers.json is not valid JSON")
    import tempfile
    tmp = os.path.join(tempfile.mkdtemp(), f"M_{sid}.yaml"); open(tmp, "wb").write(z.read(names["memo.yaml"]))
    return bad + ["memo.yaml: " + b for b in memo(tmp)]
def memo(path):
    bad = []; m = re.fullmatch(r"M_(\d{8})\.ya?ml", os.path.basename(path))
    if not m: return ["file name must be M_<your 8-digit ID>.yaml"]
    sid = m.group(1)
    if not os.path.isfile(path): return [f"file not found: {path}"]
    try:
        import yaml; f = yaml.safe_load(open(path, encoding="utf-8-sig"))
    except Exception as e: return [f"not valid YAML ({type(e).__name__}); copy the form from MEMO_FORM and keep the 'key: value' layout"]
    if not isinstance(f, dict): return ["the memo must be a list of 'key: value' lines (see MEMO_FORM)"]
    for k in ["student_id", "scenario", "slice", "e1", "e2", "e3", "flaw_code", "flaw_explanation", "decision", "conditions"]:
        if k not in f: bad.append(f"missing field: {k}")
    if bad: return bad
    if str(f["student_id"]) != sid: bad.append("student_id must match the file name")
    if f["scenario"] != scenario_of(sid): bad.append(f"your memo scenario is {scenario_of(sid)} (last four digits of your ID, mod 6)")
    if f["slice"] != slice_of(sid): bad.append(f"your data slice is {slice_of(sid)} ((last four digits of your ID // 6) mod 4)")
    for k in ("e1", "e2", "e3"):
        try:
            if not math.isfinite(float(f[k])): raise ValueError
        except Exception: bad.append(f"{k} must be a finite number")
    if f["decision"] not in ("reject", "approve_with_conditions"): bad.append("decision must be reject or approve_with_conditions")
    if f["decision"] == "approve_with_conditions" and not f["conditions"]: bad.append("approve_with_conditions needs at least one condition")
    if len(str(f["flaw_explanation"]).split()) < 15: bad.append("flaw_explanation must be at least 15 words")
    if f["flaw_code"] not in [f"F{i}" for i in range(1, 9)]: bad.append("flaw_code must be F1..F8")
    return bad
WARN = []   # informational messages only; invalid team sizes are blocking errors
USAGE = "Usage:\n  python check_submission.py team T_<leaderID>.zip <your_CairoGo_pack_folder>\n  python check_submission.py individual I_<yourID>.zip"
if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("team", "individual", "memo") or (sys.argv[1] == "team" and len(sys.argv) < 4):
        print("PROBLEMS (wrong usage)\n" + USAGE); sys.exit(2)
    try: bad = team(sys.argv[2], sys.argv[3]) if sys.argv[1] == "team" else individual(sys.argv[2]) if sys.argv[1] == "individual" else memo(sys.argv[2])
    except Exception as e: bad = [f"unexpected problem while reading your files ({type(e).__name__}); check the file is not damaged"]
    print(("OK - the SUBMISSION FORMAT is valid. This does NOT check whether your answers are correct or good." if not bad else "PROBLEMS (format only):\n- " + "\n- ".join(bad)) + ("".join("\nWARNING: " + w for w in WARN)) + "\nNote: this tool checks file names, columns, ids and required fields only - never the quality of your work."); sys.exit(1 if bad else 0)
