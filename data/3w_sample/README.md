# 3W sample

The file `wells_1_6_10s.csv.gz` holds 30 real instances of the wells WELL-00001 and WELL-00006 from the [3W Dataset](https://github.com/petrobras/3W) 2.0.0 by Petrobras, under the [Creative Commons Attribution 4.0 International licence](https://creativecommons.org/licenses/by/4.0/). The source commit of the 3W repository is ecf94f62529355e07c358bac51edea903ebaa694.

The readings were reduced to the sensors P-MON-CKP (`pck`), P-JUS-CKGL (`glck`) and T-TPT (`tpt`), rows without a label were dropped, and the values were averaged over 10 s blocks. A block carries the largest label of its seconds. The script `scripts/prepare_3w_sample.py` performs these steps.

Reference: Vargas, R. E. V. et al. (2019), A realistic and public dataset with rare undesirable real events in oil wells, Journal of Petroleum Science and Engineering, 181, 106223, doi:10.1016/j.petrol.2019.106223.
