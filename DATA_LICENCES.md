# Data licences


The kit redistributes no data file. `tsarena.tasks.fetch` downloads each file from its original
source, checks its sha256, and the task builders split and scale it in code. The manifest with
URLs and checksums is `src/tsarena/tasks/fetch.py` (`MANIFEST`).

| Source (fetch name) | Used by | Original location | Licence | Attribution |
| --- | --- | --- | --- | --- |
| `physionet2012` | `p3_physionet2012` | https://physionet.org/content/challenge-2012/1.0.0/ (`set-a/b/c.tar.gz`, `Outcomes-a/b/c.txt`) | ODC-By 1.0 | Silva et al., "Predicting in-hospital mortality of ICU patients: the PhysioNet/Computing in Cardiology Challenge 2012"; Goldberger et al., PhysioNet (2000) |
| `ushcn` | `p3_ushcn` | `small_chunked_sporadic.csv` in https://github.com/edebrouwer/gru_ode_bayes at commit `ddd0b34e884dbee1c09b6a3927d1e9ab10443af8` | MIT (repository licence) | De Brouwer et al., "GRU-ODE-Bayes" (NeurIPS 2019); underlying data: NOAA USHCN daily (NOAA terms unverified) |
| `human_activity` | `p3_activity` | https://archive.ics.uci.edu/dataset/196/localization+data+for+person+activity | CC BY 4.0 | Kaluža et al., Localization Data for Person Activity, UCI Machine Learning Repository |
| `ett` | `ltsf_etth1_*` and `ltsf_ettm1_*` (lookback 96 or 336 × horizon 96 or 720, 8 tasks), `bridge_etth2` | https://github.com/zhouhaoyi/ETDataset at commit `1d16c8f4f943005d613b5bc962e9eeb06058cf07` | CC BY-ND 4.0 (GitHub `LICENSE`) | Zhou et al., "Informer" (AAAI 2021) |
| `weather` | `ltsf_weather_*` (4 tasks) | https://www.bgc-jena.mpg.de/wetter/weather_data.html (`data/mpi_roof_2020a.zip`, `data/mpi_roof_2020b.zip`) | CC BY 4.0 (institute download page) | Max Planck Institute for Biogeochemistry, weather station on the roof |

Notes:
- ETT is CC BY-ND 4.0: do not share ETT files or files derived from them (split arrays, materialized
  task directories). Fetch the original and build the task locally.
- Weather: the two 2020 half-year files, concatenated, equal Time-Series-Library's `weather.csv`
  value for value (52,696 x 21, including 81 `-9999` sentinels, which the task keeps). A local
  copy of that `weather.csv` is accepted by `fetch(..., from_dir=...)` as a fallback.
- The task builders are our reimplementations of MIT-licensed protocol code: PyOmniTS
  (github.com/Ladbaby/PyOmniTS) and tsdm for P3, Time-Series-Library for the LTSF splits,
  Latent-ODE for the Human Activity preprocessing.
