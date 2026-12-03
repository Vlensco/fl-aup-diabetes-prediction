"""Builds nhanes1718.csv (external validation set) from the public NHANES 2017-2018 XPT files.

Download DEMO_J.xpt, BMX_J.xpt, GHB_J.xpt, GLU_J.xpt, and DIQ_J.xpt from
https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?BeginYear=2017 into a folder and run:
    python build_nhanes.py <folder> J nhanes1718.csv
    python build_nhanes.py <folder> L nhanes2123.csv   (2021-2023 cycle, files *_L.xpt)
Inclusion: adults >= 18 y in the fasting subsample with BMI, HbA1c, fasting glucose, and diabetes questionnaire.
Outcome dm = self-reported diagnosis (DIQ010 = 1) or HbA1c >= 6.5% or fasting glucose >= 126 mg/dL (ADA criteria);
dm_dx = self-reported diagnosis only. Survey weights are not used.
"""
import os
import sys

import pandas as pd

d = sys.argv[1] if len(sys.argv) > 1 else "."
sfx = sys.argv[2] if len(sys.argv) > 2 else "J"  # J = 2017-2018, L = 2021-2023
out = sys.argv[3] if len(sys.argv) > 3 else "nhanes1718.csv"
r = lambda f: pd.read_sas(os.path.join(d, f), format="xport")
demo = r(f"DEMO_{sfx}.xpt")[["SEQN", "RIAGENDR", "RIDAGEYR"]]
bmx = r(f"BMX_{sfx}.xpt")[["SEQN", "BMXBMI"]]
df = (demo.merge(bmx, on="SEQN").merge(r(f"GHB_{sfx}.xpt"), on="SEQN").merge(r(f"GLU_{sfx}.xpt"), on="SEQN")
      .merge(r(f"DIQ_{sfx}.xpt")[["SEQN", "DIQ010"]], on="SEQN"))
df = df[df.RIDAGEYR >= 18].dropna(subset=["BMXBMI", "LBXGH", "LBXGLU", "DIQ010"])
df = df[df.DIQ010.isin([1, 2, 3])]
df["dm"] = ((df.DIQ010 == 1) | (df.LBXGH >= 6.5) | (df.LBXGLU >= 126)).astype(int)
df["dm_dx"] = (df.DIQ010 == 1).astype(int)
df.to_csv(out, index=False)
print(len(df), df.dm.mean())
