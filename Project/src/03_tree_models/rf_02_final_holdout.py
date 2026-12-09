"""Random Forest: refit the selected configuration on all development listings and
evaluate it once on the holdout listings. Writes results/random_forest/final/."""
import json

import tree_common as tc
from rf_model import OUT, make_model

log = tc.setup_logging(OUT / "logs" / "rf_02_final_holdout.log")
cfg = json.loads((OUT / "cv" / "best_config.json").read_text(encoding="utf-8"))
dev, hold = tc.dev_holdout(tc.load_data())
nums, cats = tc.feature_lists(cfg["feature_set"])
fwd, inv = tc.TARGET_TRANSFORMS[cfg["target"]]
log.info(f"Configuration: {cfg['target']} / {cfg['feature_set']} / max_features={cfg['max_features']}"
         f" / min_samples_leaf={cfg['min_samples_leaf']}")

model = make_model(nums, cats, cfg["max_features"], cfg["min_samples_leaf"])
model.fit(dev[nums + cats], fwd(dev[tc.TARGET]))
tc.final_report("Random Forest", lambda X: inv(model.predict(X)), hold[nums + cats], hold, dev, OUT, log)
