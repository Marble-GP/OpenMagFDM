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

## 三角柱メッシュ(断面の三角形分割 + ギャップの円筒帯)

ボクセルの階段近似を避けるため、断面を境界適合の三角形で分割して z に押し出す。エアギャップ(27.5〜28 mm)は
構造格子の円筒帯(r 方向 `layers`、θ 方向 `sectors`)にして、回転子側を帯の 1 ステップ単位で回す。

```text
set IEEJ_BENCH=work
freecadcmd -c "exec(open(r'export_arrangement.py').read())"   # arrangement.json(全部品の断面の平面配置)
freecadcmd -c "exec(open(r'export_section.py').read())"       # section.json(部品ごとの断面ループ、2D 参照用)
freecadcmd -c "exec(open(r'export_polygons.py').read())"      # polygons.json(部品ごとの断面、線分と円弧のまま)

prism_motor_bench arrangement.json sectors=1440 layers=4 nz=2 theta_e=0          # 押し出し(2D と同じ問題)
prism_motor_bench polygons.json theta_e=180 arrangement_out=arr.json              # ポリゴンの断面から(幾何カーネル)
prism_motor_bench arrangement.json sectors=720 layers=2 theta_e=180 ends=real ^
  zgrade=2,1.5 zpad=4,1.5 padlen=20 zextra=-4.25,63.25                            # 空気層と回転子の突き出し
prism_motor_bench arrangement.json je=0 steps=20                                  # 回転子を 20 ステップ回す(コギング)
prism_motor_bench arrangement.json je=0 sweep=-60,121,1 vw=1 tol=1e-10 csv=cogging.csv   # コギング(0.25° ごと)
prism_motor_bench arrangement.json theta_e=180 sweep=0,361,2 csv=load.csv         # 同期運転の 1 電気周期(準静的)
prism_motor_bench arrangement.json theta_e=180 bh=pure_iron                       # 鉄を純鉄の B-H 曲線にする(非線形、Newton)
prism_motor_bench arrangement.json theta_e=180 bh=pure_iron sweep=0,181,4 csv=load_nl.csv
prism_motor_bench arrangement.json theta_e=180 bh=pure_iron puvw=1                # 分割統一の仮想仕事のトルクも出す
MAGFDM2D=...\MagFDMsolver.exe ./run2d_section.sh 0.0625 sx0625_t0 5e6 0 fem       # 2D 画像の参照(画素中心で塗る)
```

- `export_arrangement.py` は各部品の断面・空気の箱・ギャップの円環を `generalFuse` で分割する。共有境界は 1 本の辺になる。
- 出力: Arkkio トルク(帯全体・帯の層ごと)、z 層ごとのギャップ B_r とトルク、部品ごとの面積の CAD との差(メッシュ検査)。
  `section_vtu=` で断面、`vtu=` で三角柱と B を VTU に書く。
- `sweep=first,count,stride` は回転子の位置(帯のステップ)を順に解く準静的な過渡。相電流は
  `J_k = je cos(theta_e + sync * pole_pairs * theta_m - 2 pi k / 3)`(`sync=1` が同期運転、`pole_pairs=2`)。
  各ステップは前のステップの解から始める(解はゲージを固定して持ち越す)。`vw=1` は ±1 ステップの共エネルギーの
  差分から仮想仕事のトルクも出す(Arkkio との照合)。`csv=` にステップごとのトルク・共エネルギー・ギャップの B_r を書く。
- `bh=pure_iron` は固定子と回転子の鉄に 2D の IEEJ-D ベンチと同じ純鉄モデル
  B(H) = (H/(40+0.52H) + μ0H)/(1+exp(-0.1(H-40))) を使う(600 点の表を単調 3 次補間)。各ステップは Newton 法で、
  掃引では前のステップの解から始める。`newton_tol=1e-6`(|R|/|f|)、`newton_maxit=30`、`eta_max=0.1`(CG の許容値の
  上限)。出力に Newton の反復ごとの残差・ステップ長・CG 反復と、鉄の最大 |B| が加わる。CSV には `newton_iterations` 列が入る。
- 鎖交磁束は相ごとに 2 つ出す(出力と CSV の `psi_A..C`、`lambda_A..C`)。
  - `psi_k = ∫A·j_k dV` [Wb·m²](j_k は相の電流密度 1 あたりの電流密度)。共エネルギーとの関係は
    dW' = Σ psi_k dJ_k + T dθ。電流の周期全体で平均すると、平均トルク = −⟨Σ psi_k dJ_k/dθ⟩(電力の収支)。
    掃引が電流の周期の整数倍なら(端点を重ねても重ねなくてもよい)、掃引の最後に Arkkio の平均と並べて表示する。
  - `lambda_k` [Wb] は、相のコイル辺をすべて直列にした鎖交磁束。各コイル辺の z 方向の A の積分を、その断面で
    平均したものを、向きと `turns`(コイル辺の直列巻数、既定 1)を掛けて足す。逆起電力は e_k = −dλ_k/dt。
  - 押し出しモデルの `lambda_k / (積層長 × コイル辺の対の数)` は、2D の「A+ の平均 Az − A− の平均 Az」と比べられる。
    0.03125 mm の 2D 画像 FEM とは、θe = 180° の定格で A・B 相が 0.2〜0.3 % 以内で一致する。
- `puvw=1` は回転子のトルクを分割統一の仮想仕事でも出す。帯より回転子側をすべて(ポケットの空気も含めて)物体、
  固定子側の部品とコイルと外周を残りとし、重みはメッシュの辺に沿った距離で作る(帯と固定子側の空気で変わる)。
  IEEJ-D の標準メッシュ・定格で、Arkkio との差は静止点で 0.4 % 以内、1 電気周期の掃引で最大トルクの 0.6 % 以内。
- 押し出しモデルのトルクは、帯の分割 720〜5760 で 0.5 % 以内に収束する。同じ断面の画像からの 2D FEM は、ギャップの
  階段近似のため解像度で数 N·m/m 動く。
- 断面は、平面配置(`arrangement.json`、FreeCAD の generalFuse)のほか、部品ごとの外形(`polygons.json`: 線分と
  円弧の頂点列、DXF の bulge 形式)からも作れる。後者は solver3d の幾何カーネル(`section_geometry.h`)が、交点での
  分割、共有境界の統合、面の判定と厳密な面積の計算をする。部品は書いた順に塗り、後の部品が前の部品を覆う。
  IEEJ-D では、両者の面ごとの面積が 3e-12 で一致し、定格のトルク(純鉄)は θe = 0° で 0.013 %、180° で 0.006 % 差。

## STEP の断面(FreeCAD なし)

`MagVoxelizer --section-z` が、STEP の全ソリッドを平面で切ってポリゴンの断面を書く(OCCT。線分と円弧は厳密)。
部品の役割・角度・相・z の範囲は、`step_parts.py` が `--inspect` の体積と重心から決める(`export_motor.py` と同じ規則)。

```text
MagVoxelizer --input motor.step --inspect > inspect.json
py step_parts.py inspect.json part_data.json
MagVoxelizer --input motor.step --section-z 30 --section-box -60 -60 60 60 --part-data part_data.json --output section_step.json
prism_motor_bench section_step.json theta_e=180 bh=pure_iron
```

- FreeCAD で A03 アセンブリから書き出した STEP(ソリッドの順は `motor.step` と違う)で確認した。54 部品の輪郭の面積と
  円の半径は `polygons.json` と 1e-12 以内で一致し、平面配置は同じ 97 面になる。定格のトルク(純鉄)は θe = 0° で
  −43.0477 N·m/m(`polygons.json` と同じ)、180° で 79.7415 N·m/m(`polygons.json` は 79.7417)。断面の作成は 1 秒以内。
- 同じアセンブリの STL(17,388 三角形、円は 2〜4° ごとの弦)でも同じ手順で作れる(`--input motor.stl`)。
  固定子とコイルは頂点を共有して 1 つの網につながっているが、殻に分けると 54 ソリッドになる。断面の当てはめで
  線分 248 本・円弧 200 本・円 15 個(STEP と同じ)になり、面積は `polygons.json` と 3.5e-7 以内、平面配置は同じ 97 面。
  定格のトルクは θe = 0° で −43.0478、180° で 79.7416 N·m/m。

## 画像の断面

部品を色で塗り分けた PNG からも断面を作れる(`section_image.h`)。画素の中心で部品を決め、部品の境目を画素の辺に
沿ってたどり、線分と円弧に当てはめる。3 つ以上の部品が接する角は、そこに集まる線分・円弧への最小 2 乗で置く。
回転軸を中心とする円弧は同心にそろえ、帯の円(`band=`)に沿う境界は帯の円そのものにする。面の部品は、面の中の
画素の多数決で決める。

```text
py make2d_section.py 0.0625 ieej_0625 5e6 0 fem           # ieej_0625.png(section.json を画素中心で塗る)と ieej_0625.json
prism_motor_bench ieej_0625.json theta_e=180 bh=pure_iron  # 画像から(線分と円弧に当てはめる)
prism_motor_bench ieej_0625.json theta_e=180 bh=pure_iron fit=0 minangle=20   # 画素の辺のまま(階段)
```

- 画像の記述(JSON): `{"image": "x.png", "pixel_mm": 0.0625, "origin_mm": [x, y](画像の左下の角。省略すると画像の中心が原点),
  "air": [255, 255, 255], "parts": [{"rgb": [r, g, b], "role": "magnet", "ang": 90}, {"rgb": ..., "role": "coil", "phase": "A+"}, ...]}`。
  `parts` の `rgb` 以外のキーは部品のデータとして引き継ぐ。どの部品にもない色の画素はエラーになる(色と位置を示す)。
- `fit_tol=0.75` は、画素の辺の中点から線分・円弧までの許容距離 [画素]。出力に、鎖・接合点・線分・円弧・円の数、
  部品ごとの面積(断面と画素数)が出る。`arrangement_out=` で当てはめた平面配置を書ける。
- `fit=0` は画素の辺の階段のまま(帯の円の近く 3 画素以内だけ円に乗せる)。帯の円の分割を避けるため `minangle=20` が要る。
- 精度: IEEJ-D を帯の 30 ステップ(7.5°)回して塗った画像のトルク(純鉄、定格)を、同じく回したポリゴンの断面
  (θe = 0° で −43.05、180° で 79.71 N·m/m)と比べた。画素の大きさごとに、格子を 0.16 % ずらした 2 枚で測る。

  | 画素 [mm] | θe = 0° | θe = 180° |
  |---|---|---|
  | 0.125 / 0.1248 | +2.8 / +1.2 % | −0.18 / +0.16 % |
  | 0.0625 / 0.0624 | +0.79 / −0.14 % | +0.19 / −0.18 % |
  | 0.03125 / 0.0312 | −0.42 / −0.29 % | −0.15 / −0.12 % |
  | 階段(`fit=0`)0.0625 / 0.0624 | +1.7 / +1.2 % | −0.21 / −0.09 % |

  0.0625 mm で、部品の面積はポリゴンと 0.2 % 以内(磁石 0.02 %)。画像の元(section.json、円を 2 µm のたわみの
  折れ線で持つ)そのものがポリゴンと θe = 0° で −0.23 %、180° で −0.07 % 違い、0.03125 mm の画像はこの元と 0.2 % 以内で
  一致する。θe = 0° は形状に敏感で、格子を 0.16 % ずらすだけで 0.9 % 動く(画素が持つ情報の限界)。
- 画素の格子に平行な辺の位置は、画素単位でしか決まらない。回していない IEEJ-D の磁石は、幅 2.1 mm が 0.0625 mm で
  34 画素、0.0624 mm で 33 画素になり、面積が +1.2 / −1.8 %、トルクが θe = 180° で +0.86 / −1.1 %、0° で +1.7 / −2.2 %
  ずれる。当てはめの検証には、格子に平行な辺のない向きの画像を使う。
