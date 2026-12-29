import pandas as pd
s=pd.concat([pd.read_csv(f'base/touch111_{i}.csv') for i in [14,16]],ignore_index=True)
assert len(s)==281 and not s.duplicated(['n','case']).any()
s.to_csv('touch111.csv',index=False)
print(s.groupby(['n','stage']).agg({'case':'size','cruise_touch':'sum','impact':['mean','max'],'peak':'max'}).round(3))
print(s.query("n==110 and stage==3")[['case','stage','impact','before_descent','peak']].round(2).to_string(index=False)[:1300])
