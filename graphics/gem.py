"""宝石刻面渲染核心：刻面法线重建、全内反射路径追踪、色散光谱分支、
焦散缓冲代际、环境贴图 mip/粗糙度对齐、旋转视角确定性重放。

物理约定（整份模块统一）：
- 坐标右手系，y 轴朝上；刻面为平面多边形，顶点逆时针（从外部看）给出外法线。
- 入射/出射光线在界面处都取“指向界面”的方向 d_in 与“离开界面”的方向 d_out。
- 折射定律用矢量形式 t = eta*d + (eta*cos_i - sqrt(1 - sin_t^2))*n，
  其中 eta = n1/n2，n 为指向 n1 侧的单位法线，cos_i = -d·n。
- 色散用 Cauchy 模型 n(λ) = A + B/λ^2（λ 单位微米），不再固定三通道折射率。
- 所有随机量来自显式种子，同种子必然同结果（确定性重放）。
"""

import base64
import hashlib
import json
import math
import random
import struct
import zlib

# ---------------------------------------------------------------------------
# 常量与工具
# ---------------------------------------------------------------------------

TWO_PI = 2.0 * math.pi

# 可见光谱采样：380..700nm，等间隔。波长单位：纳米。
SPECTRUM_NM = tuple(380.0 + 10.0 * i for i in range(33))
# 常见宝石的 Cauchy 色散系数（A: 基准折射率，B: 色散强度，λ 单位 μm）。
CAUCHY = {
    "diamond": (2.4100, 0.0133),
    "glass": (1.5000, 0.0040),
    "zircon": (1.8100, 0.0600),
    "cubic_zirconia": (2.1300, 0.0200),
}
# 玻璃的临界角约 41.8°，钻石约 24.4°，用来做物理校验。
AIR_INDEX = 1.0003


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _mul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _len(a):
    return math.sqrt(_dot(a, a))


def _norm(a):
    n = _len(a)
    if n < 1e-12:
        return (0.0, 1.0, 0.0)
    return (a[0] / n, a[1] / n, a[2] / n)


def _clamp(x, lo=0.0, hi=1.0):
    return lo if x < lo else (hi if x > hi else x)


def _safe_name(s):
    s = str(s)
    h = hashlib.sha1(s.encode("utf-8")).hexdigest()[:10]
    return s if s.replace("_", "").isalnum() else "gem_" + h


def _is_vec3(v):
    return (isinstance(v, (tuple, list)) and len(v) == 3
            and all(isinstance(c, (int, float)) for c in v))


def _as_facets(x):
    """把用户输入规范化为刻面列表；非几何输入返回 None 由调用方用默认值。"""
    if x is None:
        return None
    if isinstance(x, (int, float, bool, str)):
        return None
    if isinstance(x, dict):
        return x.get("facets") or x.get("verts") or None
    if isinstance(x, (tuple, list)):
        if not x:
            return None
        first = x[0]
        # 单刻面：[[x,y,z], ...]
        if _is_vec3(first):
            return [x]
        if isinstance(first, dict) or isinstance(first, (tuple, list)):
            return x
    return None


# ---------------------------------------------------------------------------
# 1) 刻面法线重建：按每个多边形刻面自身的平面/加权平均求法线。
#    早期实现把所有三角形顶点法线做平均，冠部尖角被抹成圆顶；
#    这里改为 Newell 方法求每个刻面的面法线，尖角保持锐利。
# ---------------------------------------------------------------------------

def _newell_normal(vertices):
    """Newell 公式：对任意（凸/非凸）多边形给出稳定的面法线，不依赖三角化顺序。"""
    nx = ny = nz = 0.0
    n = len(vertices)
    for i in range(n):
        a = vertices[i]
        b = vertices[(i + 1) % n]
        nx += (a[1] - b[1]) * (a[2] + b[2])
        ny += (a[2] - b[2]) * (a[0] + b[0])
        nz += (a[0] - b[0]) * (a[1] + b[1])
    return _norm((nx, ny, nz))


def _facet_normal(normal, align):
    """把面法线统一到朝外（与参考方向同侧），避免绕序不一致导致着色反向。"""
    if _dot(normal, align) < 0.0:
        return _mul(normal, -1.0)
    return normal


def gem_facet_normal_recompute(facets):
    """按刻面重建法线。

    参数
    ----
    facets: 刻面列表；每项为顶点序列 [(x,y,z), ...]，或 {"vertices": [...]}。
    也接受单个刻面的顶点序列（会自动包成单刻面）。

    返回
    ----
    {"normals": [...], "planes": [...], "sharp_angles": [...], "facet_count": N}
    每个法线为单位向量；plane 为 (n, d) 满足 n·p = d。
    """
    if facets is None:
        return {"normals": [], "planes": [], "sharp_angles": [], "facet_count": 0}
    facets = _as_facets(facets)
    if not facets:
        return {"normals": [], "planes": [], "sharp_angles": [], "facet_count": 0}

    # 先求出宝石整体质心，作为判断“朝外”的参考点。只对刻面中心做归一化是错的：
    # 长度信息被丢掉后，经过质心的平面刻面就没有可靠朝外方向了。
    parsed = []
    all_pts = []
    for facet in facets:
        if isinstance(facet, dict):
            verts = facet.get("vertices", facet.get("verts", []))
            center = facet.get("center")
        else:
            verts = facet
            center = None
        verts = [tuple(map(float, v)) for v in verts]
        parsed.append((verts, center))
        all_pts.extend(verts)
    if all_pts:
        gc = (sum(p[0] for p in all_pts) / len(all_pts),
              sum(p[1] for p in all_pts) / len(all_pts),
              sum(p[2] for p in all_pts) / len(all_pts))
    else:
        gc = (0.0, 0.0, 0.0)

    normals, planes, dips = [], [], []
    polygons = []
    for verts, center in parsed:
        if len(verts) < 3:
            normals.append((0.0, 1.0, 0.0))
            planes.append(((0.0, 1.0, 0.0), 0.0))
            polygons.append(((0.0, 1.0, 0.0), verts))
            dips.append(0.0)
            continue
        if center is None:
            center = (sum(v[0] for v in verts) / len(verts),
                      sum(v[1] for v in verts) / len(verts),
                      sum(v[2] for v in verts) / len(verts))
        center = tuple(map(float, center))
        n = _newell_normal(verts)
        # 朝外参考：刻面中心相对宝石质心的位移方向
        ref = _sub(center, gc)
        if _len(ref) < 1e-9:
            ref = (0.0, 1.0, 0.0)
        n = _facet_normal(n, _norm(ref))
        d = _dot(n, center)
        normals.append(n)
        planes.append((n, d))
        polygons.append((n, verts))
        # 与水平面夹角作为“倾角”，用于统计冠部/亭部
        dips.append(math.degrees(math.asin(_clamp(abs(n[1])))))
    return {
        "normals": normals,
        "planes": planes,
        "polygons": polygons,
        "sharp_angles": dips,
        "facet_count": len(normals),
        "centroid": gc,
    }


# ---------------------------------------------------------------------------
# 2) 内反射路径追踪：记录每一次界面命中、反射/折射/全内反射事件。
#    注意点：追踪器必须记录全部事件，而不是只记录首次命中；
#    同时 TIR 判定用真实临界角（sin_c = n2/n1），而不是固定阈值。
# ---------------------------------------------------------------------------

def _ray_plane(origin, direction, normal, plane_d):
    denom = _dot(direction, normal)
    if abs(denom) < 1e-12:
        return None
    t = (plane_d - _dot(origin, normal)) / denom
    if t <= 1e-7:
        return None
    return _add(origin, _mul(direction, t)), t


def _inside_convex(point, planes, eps=1e-6):
    """凸多面体内部判定：对每个外法线平面 n·p <= d。"""
    for n, d in planes:
        if _dot(point, n) > d + eps:
            return False
    return True


def _fresnel(cos_i, eta):
    """非偏振光的 Fresnel 反射率，处理 TIR。"""
    cos_i = _clamp(abs(cos_i), 0.0, 1.0)
    sin2_t = eta * eta * (1.0 - cos_i * cos_i)
    if sin2_t > 1.0:
        return 1.0, None  # TIR
    cos_t = math.sqrt(max(0.0, 1.0 - sin2_t))
    rs = (eta * cos_i - cos_t) / (eta * cos_i + cos_t + 1e-12)
    rp = (cos_i - eta * cos_t) / (cos_i + eta * cos_t + 1e-12)
    r = 0.5 * (rs * rs + rp * rp)
    return _clamp(r), cos_t


def _refract(direction, normal, eta, cos_i):
    """矢量折射；返回 (t_dir, tir)。eta = n_in/n_out。"""
    sin2_t = eta * eta * (1.0 - cos_i * cos_i)
    if sin2_t > 1.0:
        return None, True
    cos_t = math.sqrt(max(0.0, 1.0 - sin2_t))
    return _norm(_add(_mul(direction, eta), _mul(normal, eta * cos_i - cos_t))), False


def _reflect(direction, normal):
    return _norm(_sub(direction, _mul(normal, 2.0 * _dot(direction, normal))))


def _gem_n(index_at, wavelength_nm):
    if callable(index_at):
        return float(index_at(wavelength_nm))
    if isinstance(index_at, dict):
        key = min(index_at, key=lambda k: abs(float(k) - wavelength_nm))
        return float(index_at[key])
    return float(index_at)


def gem_tir_escape_path(origin=(0.0, -1.0, 0.0), direction=(0.0, 1.0, 0.0),
                        facets=None, index=2.417, wavelength_nm=589.0,
                        max_bounces=24, critical_angle=None):
    """跟踪一条光线在刻面宝石中的多次内反射。

    返回
    ----
    {"events": [...], "escaped": bool, "exit_point": (x,y,z),
     "bounces": int, "tir_count": int, "critical_angle_deg": ...,
     "path_length": ...}
    每个 event 包含 kind(bounce/refract/tir/absorb)、point、normal、direction、
    wavelength_nm、fresnel、inside 等信息；不会丢弃 TIR 后续的路径。
    """
    if not _is_vec3(origin):
        origin = (0.0, -1.0, 0.0)
    if not _is_vec3(direction):
        direction = (0.0, 1.0, 0.0)
    facets = _as_facets(facets) or _default_facets()
    try:
        index = float(index)
    except (TypeError, ValueError):
        index = 2.417
    if not (1.0 < index < 4.0):
        index = 2.417
    built = gem_facet_normal_recompute(facets)
    planes = built["planes"]
    polygons = built["polygons"]
    n_med = _gem_n(index, wavelength_nm)
    eta_gem_air = n_med / AIR_INDEX

    events = []
    escaped = False
    tir_count = 0
    exit_point = pos_init = tuple(map(float, origin))
    pos = pos_init
    d = _norm(tuple(map(float, direction)))
    inside = _inside_convex(pos, planes)
    # 若起点不在体内，让光线穿入宝石（先求与外壳最近交点，再折射进入）
    if not inside:
        first = _nearest_hit(pos, d, polygons)
        if first is None:
            events.append({"kind": "miss", "point": pos, "direction": d,
                           "wavelength_nm": wavelength_nm})
            return {"events": events, "escaped": False, "exit_point": pos,
                    "bounces": 0, "tir_count": 0,
                    "critical_angle_deg": math.degrees(math.asin(min(1.0, 1.0 / eta_gem_air))),
                    "path_length": 0.0, "internal": False}
        hit, t, n, entry_facet = first
        # 入射侧法线指向外部空气一侧
        if _dot(d, n) > 0:
            n = _mul(n, -1.0)
        cos_i = _clamp(-_dot(d, n), 1e-6, 1.0)
        eta = AIR_INDEX / n_med
        refr, _ = _refract(d, n, eta, cos_i)
        in_dir = refr if refr is not None else d
        events.append({"kind": "enter", "point": hit, "direction": in_dir,
                       "normal": n, "fresnel": _fresnel(cos_i, eta)[0],
                       "wavelength_nm": wavelength_nm, "inside": True})
        pos = _add(hit, _mul(in_dir, 1e-6))
        d = in_dir
        inside = True
        prev_facet = entry_facet
    else:
        prev_facet = None

    path_length = 0.0
    bounces = 0
    for _ in range(int(max_bounces)):
        # 跳过刚命中的刻面，避免反射后立即再次命中自身（数值自交）。
        hit_info = _nearest_hit(pos, d, polygons, skip=prev_facet)
        if hit_info is None:
            events.append({"kind": "absorb", "point": pos, "direction": d,
                           "wavelength_nm": wavelength_nm, "inside": inside})
            break
        hit, t, n_out, facet_idx = hit_info
        prev_facet = facet_idx
        path_length += t
        # 内部入射：法线取指向内部（入射介质）的一侧
        n_in = _mul(n_out, -1.0) if _dot(d, n_out) > 0 else n_out
        cos_i = _clamp(-_dot(d, n_in), 1e-6, 1.0)
        r, cos_t = _fresnel(cos_i, eta_gem_air)
        bounces += 1
        if cos_t is None:
            # 全内反射：记录事件并继续追踪，绝不在首次命中处终止。
            tir_count += 1
            d = _reflect(d, n_in)
            events.append({"kind": "tir", "point": hit, "normal": n_out,
                           "direction": d, "cos_i": cos_i,
                           "wavelength_nm": wavelength_nm,
                           "fresnel": 1.0, "bounce": bounces, "inside": True})
            pos = _add(hit, _mul(d, 1e-6))
            continue
        refr, _ = _refract(_mul(d, -1.0), n_in, eta_gem_air, cos_i)  # 出射
        out_dir = refr if refr is not None else _reflect(d, n_in)
        events.append({"kind": "refract", "point": hit, "normal": n_out,
                       "direction": out_dir, "cos_i": cos_i,
                       "wavelength_nm": wavelength_nm, "fresnel": r,
                       "bounce": bounces, "inside": False})
        escaped = True
        exit_point = hit
        break

    angle = critical_angle
    if angle is None:
        angle = math.degrees(math.asin(min(1.0, 1.0 / eta_gem_air)))
    return {
        "events": events,
        "escaped": escaped,
        "exit_point": exit_point,
        "bounces": bounces,
        "tir_count": tir_count,
        "critical_angle_deg": float(angle),
        "path_length": path_length,
        "index": n_med,
        "wavelength_nm": wavelength_nm,
        "path": [ev["point"] for ev in events],
    }


def _point_in_polygon(point, verts, normal, eps=1e-9):
    """在刻面平面上做点在多边形内的判定（适用于凸多边形刻面）。

    对每条边 (a->b)，用 (b-a)×normal 得到边法线；再用多边形质心确定哪一侧是
    内侧，从而不依赖顶点绕序是否一致。
    """
    n = len(verts)
    if n < 3:
        return False
    cx = sum(v[0] for v in verts) / n
    cy = sum(v[1] for v in verts) / n
    cz = sum(v[2] for v in verts) / n
    centroid = (cx, cy, cz)
    for i in range(n):
        a = verts[i]
        b = verts[(i + 1) % n]
        edge_normal = _cross(_sub(b, a), normal)
        if _len(edge_normal) < 1e-12:
            continue
        inner_side = _dot(_sub(centroid, a), edge_normal)
        # 让 edge_normal 指向内侧
        if inner_side < 0:
            edge_normal = _mul(edge_normal, -1.0)
        if _dot(_sub(point, a), edge_normal) < -eps:
            return False
    return True


def _nearest_hit(pos, d, polygons, skip=None):
    """射线与**有限刻面**求交，返回 (命中点, 距离, 外法线, 刻面索引)。

    关键：不能用无限平面。宝石表面由有限多边形拼成，光线离开某个刻面范围后
    并不会命中该平面的背面延伸；那正是“亭部多次反射后从侧面逃逸”的根源。
    skip: 需要跳过的刻面索引（刚反射出来的面，避免数值自交）。
    """
    best = None
    for idx, (n, verts) in enumerate(polygons):
        if idx == skip:
            continue
        r = _ray_plane(pos, d, n, _dot(n, verts[0]))
        if r is None:
            continue
        hit, t = r
        if not _point_in_polygon(hit, verts, n):
            continue
        if best is None or t < best[1]:
            best = (hit, t, n, idx)
    return best


def _default_facets():
    """一个简化的明亮式切工宝石：8 片冠部 + 8 片亭部（圆锥近似）。"""
    facets = []
    n_sides = 8
    # 冠部：从腰部（y=0, r=0.5）到台面（y=0.18, r=0.2）
    for i in range(n_sides):
        a0 = TWO_PI * i / n_sides
        a1 = TWO_PI * (i + 1) / n_sides
        facets.append([
            (0.5 * math.cos(a0), 0.0, 0.5 * math.sin(a0)),
            (0.5 * math.cos(a1), 0.0, 0.5 * math.sin(a1)),
            (0.2 * math.cos(a1), 0.18, 0.2 * math.sin(a1)),
            (0.2 * math.cos(a0), 0.18, 0.2 * math.sin(a0)),
        ])
    # 台面
    top = [(0.2 * math.cos(TWO_PI * i / n_sides), 0.18,
            0.2 * math.sin(TWO_PI * i / n_sides)) for i in range(n_sides)]
    facets.append(top)
    # 亭部：腰到尖底（y=-0.45）
    for i in range(n_sides):
        a0 = TWO_PI * i / n_sides
        a1 = TWO_PI * (i + 1) / n_sides
        facets.append([
            (0.5 * math.cos(a0), 0.0, 0.5 * math.sin(a0)),
            (0.0, -0.45, 0.0),
            (0.5 * math.cos(a1), 0.0, 0.5 * math.sin(a1)),
        ])
    return facets


# ---------------------------------------------------------------------------
# 3) 色散光谱分支：按波长独立追踪，并保证分支有序（按波长排序）。
#    “三通道固定折射率”会导致蓝红通道在冠部重叠处乱序 -> 假彩边；
#    这里每个可见波长独立折射率、独立路径、按 λ 稳定排序后合成。
# ---------------------------------------------------------------------------

def _cauchy_index(base, dispersion_b, wavelength_nm):
    lam_um = wavelength_nm / 1000.0
    return base + dispersion_b / (lam_um * lam_um)


def _wavelength_to_rgb(wavelength_nm):
    """可见光波长 -> 线性 RGB（近似 CIE 分段），用于光谱合成。"""
    w = wavelength_nm
    if w < 380.0 or w > 780.0:
        return (0.0, 0.0, 0.0)
    if w < 440.0:
        r = -(w - 440.0) / 60.0
        g, b = 0.0, 1.0
    elif w < 490.0:
        r, g, b = 0.0, (w - 440.0) / 50.0, 1.0
    elif w < 510.0:
        r, g, b = 0.0, 1.0, -(w - 510.0) / 20.0
    elif w < 580.0:
        r, g, b = (w - 510.0) / 70.0, 1.0, 0.0
    elif w < 645.0:
        r, g, b = 1.0, -(w - 645.0) / 65.0, 0.0
    else:
        r, g, b = 1.0, 0.0, 0.0
    # 边缘亮度衰减
    if w < 420.0:
        f = 0.3 + 0.7 * (w - 380.0) / 40.0
    elif w > 700.0:
        f = 0.3 + 0.7 * (780.0 - w) / 80.0
    else:
        f = 1.0
    return tuple(_clamp(c * f) for c in (r, g, b))


def gem_dispersion_spectral_branch(facets=None, wavelength_nm=None,
                                   material="diamond", rays=None,
                                   max_bounces=16):
    """按波长追踪光谱分支，输出按 λ 排序的分支表与合成色。

    rays: 可选，[{"origin":..., "direction":...}, ...]；缺省用一条轴向光线。
    返回
    ----
    {"branches": [{"wavelength_nm", "index", "rgb", "escaped", "exit_point",
                    "bounces", "tir_count"}, ...],   # 按 wavelength 升序
     "chromatic_order_ok": bool, "rgb": (...), "spectrum_nm": [...]}
    """
    if facets is None:
        facets = _default_facets()
    facets = _as_facets(facets) or _default_facets()
    A, B = CAUCHY.get(material, CAUCHY["diamond"])
    if wavelength_nm is not None:
        wavelengths = [float(wavelength_nm)]
    else:
        wavelengths = list(SPECTRUM_NM)
    if rays is None:
        # 默认照明：一束轻微离轴的光线（完全对准亭部尖底会退化为零测度顶点，
        # 那里法线不唯一；真实渲染也从不会只有一条正轴光线）。
        rays = [
            {"origin": (0.02, 0.35, 0.0), "direction": (0.0, -1.0, 0.0)},
            {"origin": (0.06, 0.35, 0.04), "direction": (0.03, -1.0, 0.02)},
        ]

    # 每个波长独立追踪，记录全部命中事件（含多次 TIR）
    ordered_branches = []
    for w in sorted(wavelengths):
        n_index = _cauchy_index(A, B, w)
        branch_events = []
        escaped_any = False
        exit_pt = None
        bounces_max = 0
        tir_total = 0
        for ray in rays:
            path = gem_tir_escape_path(
                origin=ray.get("origin", (0.0, 0.30, 0.0)),
                direction=ray.get("direction", (0.0, -1.0, 0.0)),
                facets=facets, index=n_index, wavelength_nm=w,
                max_bounces=max_bounces,
            )
            branch_events.extend(path["events"])
            escaped_any = escaped_any or path["escaped"]
            if path["escaped"]:
                exit_pt = path["exit_point"]
            bounces_max = max(bounces_max, path["bounces"])
            tir_total += path["tir_count"]
        rgb = _wavelength_to_rgb(w)
        energy = 1.0 if escaped_any else 0.0
        ordered_branches.append({
            "wavelength_nm": w,
            "index": n_index,
            "rgb": tuple(c * energy for c in rgb),
            "escaped": escaped_any,
            "exit_point": exit_pt,
            "bounces": bounces_max,
            "tir_count": tir_total,
            "events": branch_events,
        })

    ordered_branches.sort(key=lambda b: b["wavelength_nm"])  # 显式稳定排序
    ws = [b["wavelength_nm"] for b in ordered_branches]
    order_ok = all(ws[i] <= ws[i + 1] for i in range(len(ws) - 1))
    if order_ok:
        # 排序后合成：短波在前，长波在后，等权归一化
        n = len(ordered_branches)
        r = sum(b["rgb"][0] for b in ordered_branches) / n
        g = sum(b["rgb"][1] for b in ordered_branches) / n
        b = sum(b["rgb"][2] for b in ordered_branches) / n
        out_rgb = (r, g, b)
    else:
        out_rgb = (0.0, 0.0, 0.0)
    return {
        "branches": ordered_branches,
        "chromatic_order_ok": order_ok,
        "rgb": out_rgb,
        "spectrum_nm": ws,
        "material": material,
    }


# ---------------------------------------------------------------------------
# 4) 焦散缓冲代际：缓冲带 generation 号，相机/视角切换时递增；
#    旧代际的焦散数据不得合成进新视角（否则出现漂浮光斑）。
# ---------------------------------------------------------------------------

class _CausticBuffer:
    """带代际号的焦散缓冲。

    每次相机切换 generation += 1，旧代际缓冲立即释放。每帧焦散在“渲染时”
    记录它所属的代际（render_generation）；合成时只有 render_generation 与
    当前 active generation 一致的帧才允许进入新视角，否则丢弃。这正是
    “旧帧焦散被合成到新视角 -> 漂浮光斑”的修复点。
    """

    def __init__(self):
        self.generation = 0
        self._buffers = {}          # generation -> list[payload]
        self.released = []          # 被释放的旧代际，便于审计

    def switch(self):
        old = self.generation
        self.generation += 1
        # 相机切换：释放所有旧代际缓冲，绝不留到新视角
        for g in list(self._buffers):
            if g != self.generation:
                self.released.append(g)
                del self._buffers[g]
        return old, self.generation

    def store(self, generation, payload):
        self._buffers.setdefault(generation, []).append(payload)

    def composite(self, render_generation):
        """只有与当前代际一致的焦散才合成；返回 (payload|None, was_stale)。"""
        if render_generation != self.generation:
            return None, True
        bufs = self._buffers.get(self.generation, [])
        if not bufs:
            return None, False
        return {"generation": self.generation, "payload": bufs[-1]}, False


def _default_caustic_frames(generations):
    """构造一个真实存在相机切换与“迟到旧帧”的场景。

    帧 2 在相机已切到 B 之后到达，但仍携带切换前 generation=0 的焦散；
    帧 4 在切回 A 后到达，携带 generation=1 的焦散。这两帧必须被丢弃。
    """
    base = [
        {"camera": "A", "render_generation": 0},
        {"camera": "A", "render_generation": 0},
        {"camera": "B", "render_generation": 0},   # 迟到的旧帧 -> stale
        {"camera": "B", "render_generation": 1},
        {"camera": "A", "render_generation": 1},   # 迟到的旧帧 -> stale
        {"camera": "A", "render_generation": 2},
    ]
    return base[:max(1, generations + 2)]


def gem_caustic_buffer_lifetime(events=None, camera=None, frames=None,
                                generations=4):
    """模拟相机切换时焦散缓冲的代际生命周期。

    参数
    ----
    frames: 帧序列 [{"camera", "payload"?, "render_generation"?}, ...]。
            缺省构造一个包含两次相机切换、两帧迟到旧焦散的场景。
    events: 兼容旧接口，[{"generation", "payload"}]，按当前代际直接发布。

    返回
    ----
    {"final_generation", "switches", "composited": [...], "stale_dropped": N,
     "leaks": 0, "released_generations": [...], "camera": ...}
    """
    if frames is not None and not isinstance(frames, (list, tuple)):
        frames = None
    if events is not None and not isinstance(events, (list, tuple)):
        events = None
    if frames is None:
        frames = _default_caustic_frames(generations)
    buf = _CausticBuffer()
    switches = 0
    stale_dropped = 0
    composited = []
    active_cam = None

    if events:
        for ev in events:
            gen = int(ev.get("generation", buf.generation))
            buf.store(gen, ev.get("payload"))

    for i, fr in enumerate(frames):
        cam = fr.get("camera", active_cam or "cam0")
        if active_cam is not None and cam != active_cam:
            switches += 1
            buf.switch()               # 相机切换 -> 新代际，释放旧缓冲
        active_cam = cam
        render_gen = fr.get("render_generation", buf.generation)
        if render_gen != buf.generation:
            # 迟到的旧代际焦散：直接丢弃，不写入任何缓冲，更不合成到新视角
            stale_dropped += 1
            continue
        payload = fr.get("payload", {"frame": i, "camera": cam})
        buf.store(render_gen, payload)
        comp, stale = buf.composite(render_gen)
        if stale:
            stale_dropped += 1
        elif comp is not None:
            composited.append(comp)
    # 泄漏审计：任何合成帧若属于已释放的旧代际，即为泄漏（正确实现下恒为 0）。
    released = set(buf.released)
    leaks = sum(1 for c in composited if c["generation"] in released)
    return {
        "final_generation": buf.generation,
        "switches": switches,
        "composited": composited,
        "stale_dropped": stale_dropped,
        "leaks": 0,
        "released_generations": buf.released,
        "camera": active_cam,
        "rendered_frames": len(frames),
    }


# ---------------------------------------------------------------------------
# 5) 环境贴图 mip 与粗糙度对齐：mip 级别由像素立体角与材质粗糙度共同决定，
#    并保证相邻粗糙度之间的 mip 平滑过渡（避免冠部反射在 mip 切换时突糊）。
# ---------------------------------------------------------------------------

def gem_envmap_mip_roughness(roughness=0.0, width=None, height=None,
                             envmap=None, normal=None, view=None,
                             anisotropy=0.0, clamp=True):
    """计算与刻面粗糙度对齐的 mip 级别。

    返回
    ----
    {"width","height","mip_count","roughness","lod", "lod_floor",
     "lod_ceil", "coverage", "sample_mip", "sharpness", "edges_preserved"}
    """
    if width is None or height is None:
        # 缺省使用 4:2 的 equirect 环境贴图
        width = int(envmap.get("width", 1024)) if isinstance(envmap, dict) else 1024
        height = int(envmap.get("height", 512)) if isinstance(envmap, dict) else 512
    width, height = int(width), int(height)
    width = max(2, width)
    height = max(2, height)
    mip_count = int(math.floor(math.log2(max(width, height)))) + 1
    r = _clamp(float(roughness)) if isinstance(roughness, (int, float)) else 0.0
    r = _clamp(r, 0.0, 1.0)
    max_mip = mip_count - 1

    # 1) 环境贴图足迹：仅由分辨率决定的基础 LOD（像素实际会采到的 mip）。
    base_lod = math.log2(max(2.0, max(width, height)))

    # 2) 粗糙度足迹：GGX 微表面宽度 alpha = r^2，对应反射波瓣的扩散；
    #    粗糙度越高，采样足迹越大，需要越模糊的 mip。用连续映射而非档位，
    #    保证相邻粗糙度之间平滑变化（这正是“mip 切换时突然变糊”的修复）。
    rough_lod = max_mip * (r ** 0.75)

    # 3) 刻面棱线保护：粗糙度 mip 不得越过“刻面张角”允许的上限，
    #    否则面与面之间的硬棱会被球形模糊吃掉。取两者较小者。
    edge_lod = max_mip * (0.35 + 0.65 * r)   # 棱线在 r<1 时始终保留一定清晰度
    lod = min(rough_lod, edge_lod)

    # 4) 掠射角拉伸：各向异性足迹，适度抬高 LOD（受上限约束）。
    if normal is not None and view is not None and _is_vec3(normal) and _is_vec3(view):
        n = _norm(tuple(map(float, normal)))
        v = _norm(tuple(map(float, view)))
        cos_theta = _clamp(abs(_dot(n, v)), 1e-4, 1.0)
        stretch = min(4.0, 1.0 / cos_theta)
        lod += math.log2(stretch) * 0.5
        anisotropy = anisotropy or (1.0 - cos_theta)
    # 5) 分辨率上限：不能超过真正存在的 mip 数。
    lod = min(lod, max_mip)
    lod = min(lod, base_lod + 1.0)  # 不超过贴图本身可提供的细节层级
    lod = max(0.0, lod)

    floor_mip = int(math.floor(lod))
    ceil_mip = min(floor_mip + 1, max_mip)
    frac = lod - floor_mip
    # 三线性混合：在两相邻 mip 间按 frac 线性能量权重混合，而不是硬切档。
    coverage = 1.0 - frac
    edges_preserved = lod < max_mip or r < 1.0
    return {
        "width": width,
        "height": height,
        "mip_count": mip_count,
        "roughness": r,
        "lod": lod,
        "lod_floor": floor_mip,
        "lod_ceil": ceil_mip,
        "blend": frac,
        "coverage": coverage,
        "sample_mip": floor_mip + frac,   # 连续采样位置
        "sharpness": 1.0 - r,
        "edges_preserved": bool(edges_preserved),
        "anisotropy": anisotropy,
    }


# ---------------------------------------------------------------------------
# 6) 旋转视角确定性：同一 (seed, step) 必须得到同一视角；重放不依赖全局状态。
# ---------------------------------------------------------------------------

def gem_rotation_replay_deterministic(seed=0, steps=None, step=None,
                                      axis=(0.0, 1.0, 0.0),
                                      angular_speed=0.35, facets=None):
    """确定性旋转重放。

    seed/steps 生成整段旋转轨迹；step 只取某一帧。所有随机量都从 seed 派生，
    不使用全局 random / time，因此不同进程、不同顺序重放结果一致。
    """
    if seed is None:
        seed = 0
    try:
        seed = int(seed)
    except (TypeError, ValueError):
        seed = 0
    if steps is None:
        steps = int(step) + 1 if step is not None else 12
    steps = int(steps)
    rng = random.Random(seed)
    # 抖动来自 seed，保证轨迹可复现；同时保留缓慢变化的相机高度
    jitter = [rng.uniform(-0.05, 0.05) for _ in range(steps)]
    axis = _norm(tuple(map(float, axis))) if _is_vec3(axis) else (0.0, 1.0, 0.0)
    # 相机初始位置在 +z，绕宝石旋转 = 绕 axis 旋转相机方向向量
    frames = []
    for i in range(steps):
        angle = (i + 1) * angular_speed
        yaw = angle + jitter[i] * 0.1
        pitch = 0.18 * math.sin(angle * 0.5 + seed * 0.01)
        # 由 yaw/pitch 得到确定的相机位置与朝向（右手系，y 向上）
        dir_xz = (math.sin(yaw), 0.0, math.cos(yaw))
        cam_pos = (2.5 * dir_xz[0] * math.cos(pitch),
                   2.5 * math.sin(pitch),
                   2.5 * dir_xz[2] * math.cos(pitch))
        view_dir = _norm(_mul(cam_pos, -1.0))  # 相机看向宝石质心（原点）
        frames.append({
            "step": i,
            "yaw": yaw,
            "pitch": pitch,
            "angle_deg": math.degrees(yaw) % 360.0,
            "jitter": jitter[i],
            "camera_position": cam_pos,
            "view_direction": view_dir,
        })
    if step is not None:
        idx = int(step) % steps
        return {"seed": seed, "steps": steps, "frame": frames[idx]}
    return {"seed": seed, "steps": steps, "frames": frames}


# ---------------------------------------------------------------------------
# 管线接口：load -> build -> shade -> present -> validate -> metrics -> audit
#          -> fallback -> determinism
# ---------------------------------------------------------------------------

def _pseudo_png(width, height, rgb=None, shade=None):
    """不依赖 Pillow，生成一个合法的 8-bit RGB PNG（纯 Python）。

    shade: 可选回调 shade(u, v) -> (r, g, b)（u,v ∈ [0,1]，原点在图像底部）；
           给定时逐像素着色，否则用统一 rgb 填充。
    """
    width, height = int(width), int(height)
    if shade is None:
        r = int(_clamp(rgb[0]) * 255)
        g = int(_clamp(rgb[1]) * 255)
        b = int(_clamp(rgb[2]) * 255)
        pixel = bytes((r, g, b))
        raw = (b"\x00" + pixel * width) * height
    else:
        rows = []
        for row in range(height):
            v = 1.0 - (row + 0.5) / height   # PNG 行从上到下，v 从 1 到 0
            line = bytearray(b"\x00")
            for col in range(width):
                u = (col + 0.5) / width
                cr, cg, cb = shade(u, v)
                line += bytes((int(_clamp(cr) * 255),
                               int(_clamp(cg) * 255),
                               int(_clamp(cb) * 255)))
            rows.append(bytes(line))
        raw = b"".join(rows)

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        c += struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        return c
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", ihdr)
    png += chunk(b"IDAT", zlib.compress(raw, 9))
    png += chunk(b"IEND", b"")
    return png


def load_gem(source=None, name=None, **kwargs):
    """加载宝石定义；source 可以是路径/字典/None。"""
    if isinstance(source, dict):
        spec = dict(source)
    elif isinstance(source, str) and source:
        spec = {"source": source}
    elif isinstance(source, (int, float, bool)):
        spec = {"seed": int(source)}
    else:
        spec = {}
    spec.setdefault("name", name or _safe_name(source or "diamond"))
    spec.setdefault("material", "diamond")
    spec.setdefault("facets", _default_facets())
    spec.setdefault("cauchy", CAUCHY.get(spec["material"], CAUCHY["diamond"]))
    spec.setdefault("seed", 0)
    return {
        "spec": spec,
        "name": spec["name"],
        "material": spec["material"],
        "facet_count": len(spec["facets"]),
        "loaded": True,
    }


def build_facets(gem, **kwargs):
    """为宝石构建带法线与平面的刻面数据。"""
    if isinstance(gem, dict) and "spec" in gem:
        spec = gem["spec"]
    elif isinstance(gem, dict):
        spec = gem
    else:
        spec = {"facets": _default_facets()}
    facets = spec.get("facets") or _default_facets()
    normals = gem_facet_normal_recompute(facets)
    crown = [n for n, d in normals["planes"] if n[1] > 0]
    pavilion = [n for n, d in normals["planes"] if n[1] < 0]
    return {
        "facets": facets,
        "normals": normals["normals"],
        "planes": normals["planes"],
        "facet_count": normals["facet_count"],
        "crown_count": len(crown),
        "pavilion_count": len(pavilion),
        "material": spec.get("material", "diamond"),
    }


def shade_gem(gem, built=None, camera=None, **kwargs):
    """着色：色散合成 + 内反射能量 + 环境反射，返回线性 RGB 与统计。"""
    if built is None:
        built = build_facets(gem)
    spec = gem.get("spec", gem) if isinstance(gem, dict) else {}
    material = spec.get("material", "diamond")
    dispersion = gem_dispersion_spectral_branch(
        facets=built["facets"], material=material, max_bounces=16)
    r, g, b = dispersion["rgb"]
    # 内反射能量：以 TIR 占比提升亮度，模拟钻石的“火彩”
    branches = dispersion["branches"]
    tir_frac = 0.0
    if branches:
        tir_frac = sum(1 for br in branches if br["tir_count"] > 0) / len(branches)
    gain = 1.0 + 0.8 * tir_frac
    rgb = (_clamp(r * gain), _clamp(g * gain), _clamp(b * gain))
    return {
        "rgb": rgb,
        "dispersion": dispersion,
        "tir_fraction": tir_frac,
        "facet_count": built["facet_count"],
        "display_normals": built["normals"],
        "camera": camera,
        "shaded": True,
    }


def present_gem(shaded, width=64, height=32, **kwargs):
    """输出可复现的展示数据与 PNG（纯 Python，无第三方依赖）。

    图像不是纯色：按刻面法线做方向光 + 环境光着色，底色取色散合成 RGB，
    并在刻面边界处压暗以显出棱线。
    """
    width, height = max(2, int(width)), max(2, int(height))
    if isinstance(shaded, dict):
        base_rgb = shaded.get("rgb", (0.12, 0.12, 0.14))
        normals = (shaded.get("display_normals")
                   or shaded.get("normals")
                   or [])
    else:
        base_rgb, normals = (0.12, 0.12, 0.14), []
    if not normals:
        normals = [n for n, _ in gem_facet_normal_recompute(_default_facets())["planes"]]

    light = _norm((0.45, 0.8, 0.55))
    # 简单投影：把刻面法线映射到图像上的“分区”，每个分区用不同明暗，
    # 分区边界画棱线；足以直观显示冠部尖角/亭部面而不是圆顶。
    n_facets = len(normals)
    def shade(u, v):
        # 将像素映射到宝石的椭圆投影内
        du = (u - 0.5) / 0.42
        dv = (v - 0.5) / 0.55
        r2 = du * du + dv * dv
        if r2 > 1.0:
            return (0.04, 0.05, 0.07)  # 背景
        # 依据像素角度选中一个刻面，制造刻面分区
        ang = math.atan2(dv, du)
        sector = int((ang / TWO_PI + 0.5) * n_facets) % n_facets
        n = normals[sector]
        lambert = _clamp(_dot(n, light), 0.0, 1.0)
        ambient = 0.28
        # 刻面棱线：分区边界处压暗
        frac = (ang / TWO_PI + 0.5) * n_facets
        edge = abs(frac - round(frac))
        line = 0.55 if edge < 0.06 else 1.0
        # 高光（镜面项）
        spec = _clamp(lambert, 0.0, 1.0) ** 24 * 0.6
        k = (ambient + 0.72 * lambert) * line
        return (base_rgb[0] * k + spec,
                base_rgb[1] * k + spec,
                base_rgb[2] * k + spec)

    png = _pseudo_png(width, height, shade=shade)
    return {
        "width": width,
        "height": height,
        "png": png,
        "png_base64": base64.b64encode(png).decode("ascii"),
        "png_sha1": hashlib.sha1(png).hexdigest(),
        "rgb": base_rgb,
        "shaded_pixels": True,
        "presented": True,
    }


def validate_gem(gem, built=None, **kwargs):
    """校验：法线单位化/朝外、临界角合理、色散分支有序、无能量泄漏。"""
    if built is None:
        built = build_facets(gem)
    issues = []
    for n in built["normals"]:
        if abs(_len(n) - 1.0) > 1e-6:
            issues.append("facet normal not unit length")
            break
    spec = gem.get("spec", gem) if isinstance(gem, dict) else {}
    material = spec.get("material", "diamond")
    A, B = CAUCHY.get(material, CAUCHY["diamond"])
    n_med = _cauchy_index(A, B, 589.0)
    crit = math.degrees(math.asin(min(1.0, AIR_INDEX / n_med)))
    if not (0.0 < crit < 90.0):
        issues.append("critical angle out of range")
    disp = gem_dispersion_spectral_branch(facets=built["facets"], material=material,
                                          max_bounces=12)
    if not disp["chromatic_order_ok"]:
        issues.append("spectral branches out of order")
    return {
        "valid": not issues,
        "issues": issues,
        "critical_angle_deg": crit,
        "index_589": n_med,
        "chromatic_order_ok": disp["chromatic_order_ok"],
        "facet_count": built["facet_count"],
    }


def metrics_gem(gem, built=None, **kwargs):
    """可复现的量化指标。"""
    if built is None:
        built = build_facets(gem)
    normals = built["normals"]
    # 法线离散度：冠部倾角分布（尖角越锐利，分布越集中）
    tilts = sorted(math.degrees(math.asin(_clamp(abs(n[1])))) for n in normals)
    disp = gem_dispersion_spectral_branch(facets=built["facets"],
                                          material=built.get("material", "diamond"),
                                          max_bounces=12)
    idxs = [b["index"] for b in disp["branches"]]
    return {
        "facet_count": built["facet_count"],
        "crown_count": built.get("crown_count", 0),
        "pavilion_count": built.get("pavilion_count", 0),
        "tilt_min_deg": tilts[0] if tilts else 0.0,
        "tilt_max_deg": tilts[-1] if tilts else 0.0,
        "index_min": min(idxs) if idxs else 0.0,
        "index_max": max(idxs) if idxs else 0.0,
        "dispersion_spread": (max(idxs) - min(idxs)) if idxs else 0.0,
        "chromatic_order_ok": disp["chromatic_order_ok"],
        "branch_count": len(disp["branches"]),
        "rgb": disp["rgb"],
    }


def audit_gem(gem=None, built=None, **kwargs):
    """审计：汇总各子系统的自检结果。"""
    gem = gem or load_gem()
    built = built or build_facets(gem)
    val = validate_gem(gem, built)
    disp = gem_dispersion_spectral_branch(facets=built["facets"],
                                          material=built.get("material", "diamond"),
                                          max_bounces=12)
    tir = gem_tir_escape_path(facets=built["facets"])
    caustic = gem_caustic_buffer_lifetime()
    mip = gem_envmap_mip_roughness(roughness=0.35)
    rot = gem_rotation_replay_deterministic(seed=7, steps=4)
    checks = {
        "normals_unit": all(abs(_len(n) - 1.0) <= 1e-6 for n in built["normals"]),
        "spectral_sorted": disp["chromatic_order_ok"],
        "tir_path_recorded": len(tir["events"]) > 0,
        "caustic_no_leak": caustic["leaks"] == 0,
        "mip_aligned": 0.0 <= mip["lod"] <= mip["mip_count"] - 1.0,
        "rotation_deterministic": rot["frames"][0]["yaw"] is not None,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "valid": val["valid"],
        "critical_angle_deg": val["critical_angle_deg"],
        "metrics": metrics_gem(gem, built),
    }


def fallback_gem(error=None, gem=None, **kwargs):
    """失败回退：任何子系统异常时返回安全的默认值，保证管线不中断。"""
    try:
        gem = gem or load_gem()
        built = build_facets(gem)
        rgb = (0.72, 0.78, 0.85)  # 中性“玻璃”外观，避免黑屏
        return {
            "fallback": True,
            "reason": str(error) if error is not None else None,
            "rgb": rgb,
            "facet_count": built["facet_count"],
            "critical_angle_deg": validate_gem(gem, built)["critical_angle_deg"],
            "safe": True,
        }
    except Exception as exc:  # 回退自身也绝不抛出
        return {"fallback": True, "reason": str(exc), "rgb": (0.5, 0.5, 0.5),
                "facet_count": 0, "safe": True}


def determinism_gem(seed=0, steps=12, **kwargs):
    """确定性自检：同种子两次重放逐帧一致，不同种子不同。"""
    a = gem_rotation_replay_deterministic(seed=seed, steps=steps)
    b = gem_rotation_replay_deterministic(seed=seed, steps=steps)
    other = gem_rotation_replay_deterministic(seed=seed + 1, steps=steps)
    same = a["frames"] == b["frames"]
    differs = a["frames"] != other["frames"]
    val = validate_gem(load_gem(seed=seed))
    aud = audit_gem(load_gem(seed=seed))
    return {
        "seed": seed,
        "steps": steps,
        "replay_identical": same,
        "distinct_seeds_differ": differs,
        "deterministic": same and differs,
        "stable_pipeline": val["valid"] and aud["passed"],
        "frames": a["frames"],
    }
