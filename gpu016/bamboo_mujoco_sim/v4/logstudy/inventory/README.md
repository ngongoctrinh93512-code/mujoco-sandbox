# 历史吊运数据目录核对

运行位置为本机工作目录。仅对历史研究数据执行本地关联，无浏览器、账户请求或登录操作。

```bash
umask 077
source /data/bamboo_mujoco_sim/.venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python ids.py
python inventory.py
```

* ids.py 将历史 lifting_record_ids 与两份作业表中作业方式为吊运的 R 集取并。剔除不匹配 R 加数字格式的记录。生成内部单列文件 lift_ids.txt，权限 600，无标题，严禁外发。
* inventory.py 仅输出不含个人信息的 summary.json。account 字段去首尾空白、大小写归一后统计目录数，不能视作自然人数。历史快照仅纳入完整标志成立且条数与清单一致的 flight_records_all.json。以 serial_number 对齐 record_id，仅将同时有平台 id 的记录计作可关联。索引就绪不代表能够下载，也不能计作授权状态。
* 吊运口径与研究样本池分开。authority 为两种来源并集，authority_only 是输入清单独有，operation_only 是作业表独有。bamboo_v2 另核对竹山数据集原始范围与竹山主样本。authority_KML_index 只计索引存在，不代表有有效轨迹。
* logstudy 以现有 matched、sample、quality、align 子目录和 diagnosis 为阶段。quality 中无法关联到当前样本记录的参考片不计入已关联完成数。此处为盘点快照，不表示后续动态采集完成数。
* 不在结果中输出账号、位置或业务标识。新补采须独立使用获授权的完整业务列表复核。重复账号跟重复 R 单独统计，研究汇总以 R 去重。
