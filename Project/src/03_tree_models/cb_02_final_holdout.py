"""CatBoost: refit the selected configuration on all development listings with a fixed
number of trees, and evaluate it once on the holdout listings. Writes results/catboost/final/."""
import json

from catboost import Pool

import tree_common as tc
from cb_model import OUT, make_model, prepare_X

log = tc.setup_logging(OUT / "logs" / "cb_02_final_holdout.log")
cfg = json.loads((OUT / "cv" / "best_config.json").read_text(encoding="utf-8"))
dev, hold = tc.dev_holdout(tc.load_data())
nums, cats = tc.feature_lists(cfg["feature_set"])
fwd, inv = tc.TARGET_TRANSFORMS[cfg["target"]]
log.info(f"Configuration: {cfg['target']} / {cfg['feature_set']} / depth={cfg['depth']} / "
         f"l2_leaf_reg={cfg['l2_leaf_reg']} / trees={cfg['final_iterations']}")

model = make_model(cfg["depth"], cfg["l2_leaf_reg"], iterations=cfg["final_iterations"],
                   early_stop=False)
model.fit(Pool(prepare_X(dev, nums, cats), fwd(dev[tc.TARGET]), cat_features=cats))
tc.final_report("CatBoost", lambda X: inv(model.predict(X)), prepare_X(hold, nums, cats),
                hold, dev, OUT, log)
