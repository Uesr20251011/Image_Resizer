# img-resize-tool

用于批量将爬虫图片标准化为训练集可用尺寸，并自动筛查高风险样本。

## 安装

```powershell
python -m pip install -e .[dev]
```

## 运行

固定尺寸：

```powershell
python -m img_resize_tool --input .\raw --output .\processed --mode fixed --size 1024x1024 --recursive
```

分桶尺寸：

```powershell
python -m img_resize_tool --input .\raw --output .\processed --mode bucket --preset standard --recursive
```

导出报告：

```powershell
python -m img_resize_tool --input .\raw --output .\processed --mode bucket --report-json .\processed\report.json
```

导出便于人工复查排序的 CSV 报告：

```powershell
python -m img_resize_tool --input .\raw --output .\processed --mode bucket --report-json .\processed\report.json --report-csv .\processed\report.csv
```
