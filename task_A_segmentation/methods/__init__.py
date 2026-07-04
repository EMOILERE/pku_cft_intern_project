"""任务 A: 15+ 种 3D 医学/显微成像分割方法的最小可跑实现。

命名约定：每个 .py 都暴露：
  NAME:   str        -- 方法名
  FAMILY: str        -- cnn / transformer / mamba / classical / prompt / hybrid
  NOTES:  str        -- 一句话原理
  build_model(**kw)  -- 返回 nn.Module，输入 (N,1,Z,Y,X)，输出同尺寸 logits
  main()             -- 独立跑，产出 outputs/*.png 和一份 MethodResult

`registry.py` 会自动发现所有方法。
"""
