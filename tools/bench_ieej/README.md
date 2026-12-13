# IEEJ-D モーターの 3D ベンチ

エンドワインディングなしの柱状 IEEJ-D モーター(FreeCAD)を、3D 試作ソルバー(`solver3d/motor_bench`)と
現行の 2D ソルバーで解き、結果を比較する。

- 上下面を A の接線成分 = 0(ディリクレ)にした**押し出しモデル**は、理論上 2D と同じ問題になる。
- 上下に空気層を取り、コイルを上下面まで直線で延長した**空気層モデル**は、端効果(磁束密度の z 方向の勾配、回転子の突き出し)を見る。

モデル本体(STEP、`parts.json`)はリポジトリに含めない。FreeCAD の A03 アセンブリから作る。

## 手順

```text
set IEEJ_SRC=...\A03_IEEJ_Dmotor_assy.FCStd
set IEEJ_OUT=work
freecadcmd -c "exec(open(r'export_motor.py').read())"        # motor.step, parts.json

# 押し出しモデル(z 方向 0〜60 mm。回転子の突き出しは領域で切る)
MagVoxelizer --input motor.step --output ext --spacing-mm 0.25 0.25 7.5 ^
  --bounds-mm -60 -60 0 60 60 60 --material-map materials.json --no-surface
# 空気層モデル(積層 0〜60 mm、上下に 20 mm)
MagVoxelizer --input motor.step --output air --spacing-mm 0.5 0.5 2.5 ^
  --bounds-mm -60 -60 -20 60 60 80 --material-map materials.json --no-surface

motor_bench ext/model.vti parts.json je=5e6 theta_e=0 pc=jacobi
MAGFDM2D=...\MagFDMsolver.exe ./run2d.sh <断面のボクセル> tag 5e6 0 fdm
```

`materials.json` は固定子・回転子 = 1、磁石 = 2、コイル = 3(`{"solid_material_ids": [...]}`、STEP の順)。
2D の参照は、同じボクセルの中央断面から `make2d.py` が作る(`z` 方向の長さ 1 層のボクセルを別に作ってもよい)。

## 注意

- 2D ソルバーの Az の TIFF は**上下反転**して書き出される(`cmp_az.py` が補正する)。
- 磁化は `angle` が `(cos, sin)` の向き(2D・3D で同じ規約)。極性は 0°/180° の磁石が内向き、90°/270° が外向き。
- 磁化は規約どおり `M0 = Br / (mu0 mur)`。電流は群ごとの電流密度 `je` の 3 相(`theta_e` で位相)。
- コイルの電流は、`coil=extend`(既定)で、空気中を上下面まで直線で延長する。`coil=project` は、
  積層の端でコイルが終わるまま源の発散を除去する射影に任せるが、電流が領域全体に拡散して磁束密度を人工的に
  下げる(空気層モデルで中央のギャップ磁束密度が約 20% 低下する)。
- 電流を指定した静磁界のみ。トルクは `Amperian`、`Arkkio`、応力法の 3 通りを出す。ギャップが数セルの解像度では、
  トルクは手法間で ±10 N·m/m 程度ばらつく(部分体積率の課題)。
