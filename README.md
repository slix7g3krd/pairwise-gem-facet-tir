# pairwise-gem-facet-tir

## 领域

游戏、图形与多媒体

## 主题

宝石刻面全内反射与色散

## 说明

刻面法线重建、内反射路径追踪、光谱分支排序。

初始状态下 `graphics/gem.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
