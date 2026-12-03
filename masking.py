import numpy as np
import taichi as ti
import taichi.math as tm
from imageio.v3 import imread, imwrite
from common import texelFetchRepeat, linear_to_srgb

phosphors = ti.Vector.field(n=3, dtype=float, shape=3)
phosphors[0] = tm.vec3(1.0, 0.0, 0.0)
phosphors[1] = tm.vec3(0.0, 1.0, 0.0)
phosphors[2] = tm.vec3(0.0, 0.0, 1.0)


def blend_mask(
    mask: np.ndarray,
    pixel_value: np.ndarray,
    mask_coverage: float,
    mitigation: float = 1.0,
) -> np.ndarray:
    """
    Blend the mask with the input pixel values, matching the logic of
    blend_mask in slang-shaders/shaders/mask.inc.

    Parameters:
        mask: Mask RGB values, shape (..., 3), in range [0, 1].
        pixel_value: Original image RGB values, shape (..., 3), in range [0, 1].
        mask_coverage: Inverse of the integral of the mask (e.g. 2.0, 3.0).
        mitigation: Level of brightness loss mitigation in [0.0, 1.0].
                    0.0: No brightness loss mitigation (pure mask multiplication).
                    1.0: Full brightness loss mitigation.

    Returns:
        Blended image array of same shape and float32 dtype.
    """
    if mask_coverage <= 1.0:
        return pixel_value

    cov = np.float32(mask_coverage)
    mit = np.float32(mitigation)
    strength = (1.0 / cov) * (1.0 - mit) + mit
    v = pixel_value * strength

    a = np.minimum((v - 1.0) / (1.0 - cov), v)
    b = np.maximum((1.0 - cov * v) / (1.0 - cov), 0.0)
    return (cov * a * mask + b)


@ti.func
def blend_mask_taichi(
    mask: tm.vec3, pixel_value: tm.vec3, mask_coverage: float, mitigation: float
) -> tm.vec3:
    result = pixel_value
    if mask_coverage > 1.0 + 1.0e-5:
        strength = tm.mix(1.0 / mask_coverage, 1.0, mitigation)
        v = pixel_value * strength
        a = tm.min((v - 1.0) / (1.0 - mask_coverage), v)
        b = tm.max((1.0 - mask_coverage * v) / (1.0 - mask_coverage), tm.vec3(0.0))
        result = mask_coverage * a * mask + b
    return result


DEFAULT_MASK_TRIADS = 500.0


def resolve_auto_mask_width(out_width: int, mask_triads: float = DEFAULT_MASK_TRIADS) -> int:
    """Target mask_triads across the output width, matching mask.inc."""
    return int(np.floor(out_width / mask_triads + 0.5))


def generate_subpixel_mask(
    shape: tuple[int, ...],
    mask_pattern: int = -1,
    mask_triads: float = DEFAULT_MASK_TRIADS,
) -> tuple[np.ndarray, float]:
    out_height, out_width = shape[:2]
    if mask_pattern == -1:
        period = min(max(resolve_auto_mask_width(out_width, mask_triads), 2), 5)
    elif mask_pattern in (0, 1, 2, 3, 4):
        period = min(mask_pattern + 2, 5)
    else:
        raise AssertionError('Unhandled mask pattern')

    if period == 2:
        mask_tile = np.array([[1, 0, 1], [0, 1, 0]])  # <=1080p
        mask_coverage = 2.0
    elif period == 3:
        mask_tile = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]])  # 1080p/1440p
        mask_coverage = 3.0
    elif period == 4:
        mask_tile = np.array([[1, 0, 0], [1, 1, 0], [0, 1, 1], [0, 0, 1]])  # 1440p/4k
        mask_coverage = 2.0
    else:  # period == 5
        mask_tile = np.array([[1, 0, 0], [1, 0, 1], [0, 0, 1], [0, 1, 0], [0, 1, 0]])  # 4k, lower TVL
        mask_coverage = 15.0 / 6.0
    # TODO ? For BGR subpixel arrangement, just transpose red and blue.
    mask = np.broadcast_to(mask_tile[np.arange(out_width) % mask_tile.shape[0]], (out_height, out_width, 3))
    return mask.astype(np.float32), float(mask_coverage)


def generate_coverage_mask(shape: tuple[int, ...], mask_triads: float) -> tuple[np.ndarray, float]:
    out_height, out_width = shape[:2]
    field_out = np.empty((out_height, out_width, 3), dtype=np.float32)
    coverage_mask_fragment(field_out, mask_triads)
    return field_out, 3.0


@ti.kernel
def coverage_mask_fragment(field_out: ti.types.ndarray(dtype=tm.vec3, ndim=2), mask_triads: float):
    (out_height, out_width) = field_out.shape
    OutputSize = tm.vec4(out_width, out_height, 1 / out_width, 1 / out_height)
    for y, x in field_out:
        vTexCoord = tm.vec2((x + 0.5) / out_width, (y + 0.5) / out_height)
        field_out[y, x] = coverage_mask_taichi(vTexCoord, OutputSize, mask_triads)
    return


@ti.func
def coverage_mask_taichi(vTexCoord: tm.vec2, OutputSize: tm.vec4, mask_triads: float) -> tm.vec3:
    # Working in [0, mask_triads + 1) coordinate space to find the phosphor edges.
    x = vTexCoord.x * mask_triads
    phosphor_left_edge = tm.floor(x + tm.vec3(1.0 / 3.0, 0.0, -1.0 / 3.0)) + tm.vec3(0.0, 1.0 / 3.0, 2.0 / 3.0)
    # Working in [0, OutputSize.x + 1) coordinate space for the coverage.
    x = vTexCoord.x * OutputSize.x
    phosphor_left_edge = phosphor_left_edge / mask_triads * OutputSize.x
    phosphor_right_edge = phosphor_left_edge + OutputSize.x / mask_triads / 3.0
    mask = tm.clamp(min(x + 0.5, phosphor_right_edge) - max(x - 0.5, phosphor_left_edge), 0.0, 1.0)
    return mask


def generate_bandlimit_mask(shape: tuple[int, ...], mask_triads: float, smoothness: float = 0.0) -> tuple[np.ndarray, float]:
    out_height, out_width = shape[:2]
    field_out = np.empty((out_height, out_width, 3), dtype=np.float32)
    bandlimit_mask_fragment(field_out, mask_triads, smoothness)
    return field_out, 3.0


@ti.kernel
def bandlimit_mask_fragment(field_out: ti.types.ndarray(dtype=tm.vec3, ndim=2), mask_triads: float, smoothness: float):
    (out_height, out_width) = field_out.shape
    OutputSize = tm.vec4(out_width, out_height, 1 / out_width, 1 / out_height)
    for y, x in field_out:
        vTexCoord = tm.vec2((x + 0.5) / out_width, (y + 0.5) / out_height)
        field_out[y, x] = bandlimit_mask_taichi2(vTexCoord, OutputSize, mask_triads, smoothness)
    return


@ti.func
def bandlimit_mask_taichi2(vTexCoord: tm.vec2, OutputSize: tm.vec4, mask_triads: float, smoothness: float) -> tm.vec3:
    # With unrolled loops and common terms collapsed for performance
    w = (mask_triads * 3.0) / OutputSize.x * (1.0 + smoothness)
    x = mask_triads * 3.0 * vTexCoord.x
    mask = tm.vec3(0.0)
    if w < 0.5:
        x1 = tm.clamp((x - tm.round(x)) / w, -1.0, 1.0)
        p0 = phosphors[int(tm.round(x) - 1.0) % 3]
        p1 = phosphors[int(tm.round(x)) % 3]
        mask = np.pi * (p0 + p1) + (p1 - p0) * (np.pi * x1 + tm.sin(np.pi * x1))
        mask /= 2.0 * np.pi
    elif w < 1.0:
        x1 = tm.clamp((x - tm.floor(x)) / w, -1.0, 1.0)
        x2 = tm.clamp((x - (tm.floor(x) + 1.0)) / w, -1.0, 1.0)
        p0 = phosphors[int(tm.floor(x) - 1.0) % 3]
        p1 = phosphors[int(tm.floor(x)) % 3]
        p2 = phosphors[int(tm.floor(x) + 1.0) % 3]
        mask = np.pi * (p0 + p2) + \
            (p1 - p0) * (np.pi * x1 + tm.sin(np.pi * x1)) + \
            (p2 - p1) * (np.pi * x2 + tm.sin(np.pi * x2))
        mask /= 2.0 * np.pi
    elif w < 1.5:
        x1 = tm.clamp((x - (tm.round(x) - 1.0)) / w, -1.0, 1.0)
        x2 = tm.clamp((x - tm.round(x)) / w, -1.0, 1.0)
        x3 = tm.clamp((x - (tm.round(x) + 1.0)) / w, -1.0, 1.0)
        p0 = phosphors[int(tm.round(x) - 2.0) % 3]
        p1 = phosphors[int(tm.round(x) - 1.0) % 3]
        p2 = phosphors[int(tm.round(x)) % 3]
        p3 = phosphors[int(tm.round(x) + 1.0) % 3]
        mask = np.pi * (p0 + p3) + \
            (p1 - p0) * (np.pi * x1 + tm.sin(np.pi * x1)) + \
            (p2 - p1) * (np.pi * x2 + tm.sin(np.pi * x2)) + \
            (p3 - p2) * (np.pi * x3 + tm.sin(np.pi * x3))
        mask /= 2.0 * np.pi
    else:
        start = tm.floor(x - w)
        p0 = phosphors[int(start) % 3]
        mask = p0
        edge = start + 1.0
        while edge < x + w:
            p1 = p0.brg
            u = (x - edge) / w
            mask += (p1 - p0) * (0.5 + 0.5 * (u + tm.sin(np.pi * u) / np.pi))
            p0 = p1
            edge += 1.0

    return tm.clamp(mask, 0.0, 1.0)


def apply_rgb_mask(
    pixel_value: np.ndarray,
    mask_pattern: int = -1,
    smoothness: float = 0.0,
    mitigation: float = 1.0,
    mask_triads: float = DEFAULT_MASK_TRIADS,
) -> np.ndarray:
    """Pixel-locked harmonic RGB aperture grille parameterized by integer
    pixels per triad, matching apply_rgb_mask in slang-shaders/shaders/mask.inc.

    mask_pattern: -1=auto (targeting mask_triads, off when < 3), 0=2px (off),
    1=3px, 2=4px, 3=5px, 4=6px.
    """
    img = np.asarray(pixel_value, dtype=np.float32)
    out_width = img.shape[1]
    if mask_pattern == -1:
        p_int = resolve_auto_mask_width(out_width, mask_triads)
    elif mask_pattern in (0, 1, 2, 3, 4):
        p_int = mask_pattern + 2
    else:
        raise AssertionError('Unhandled mask pattern')

    if p_int < 3:
        return img.copy()

    # Bit-exact float remainder matching the Slang shader.
    p = np.float32(p_int)
    inv_p = np.float32(1.0) / p
    px = np.arange(out_width, dtype=np.float32) + np.float32(0.5)
    k = np.floor(px) - p * np.floor(px * inv_p)

    # Center Green on an integer pixel with left-to-right RGB order.
    phase = np.float32(2.0 * np.pi) * (k - np.floor(np.float32(0.5) * p)) * inv_p
    cs, sn = np.cos(phase), np.sin(phase)
    c1 = np.stack((
        np.float32(-0.5) * cs - np.float32(0.86602540378) * sn,
        cs,
        np.float32(-0.5) * cs + np.float32(0.86602540378) * sn,
    ), axis=-1).astype(np.float32)

    mit_f = np.float32(mitigation)
    u = np.float32(1.0 - smoothness)

    if p_int == 3:
        dc0_f = np.float32(1.0 / 3.0)
        v = img * (dc0_f * (np.float32(1.0) - mit_f) + mit_f)
        a1 = np.maximum(
            np.minimum(np.float32(2.0) * v, np.float32(1.0) - v),
            np.float32(0.0),
        )
        return (v + (a1 * u) * c1).astype(np.float32)

    c2 = (np.float32(2.0) * c1 * c1 - np.float32(1.0)).astype(np.float32)
    dc0_f = np.float32(0.375)
    v = img * (dc0_f * (np.float32(1.0) - mit_f) + mit_f)
    v_scaled = v / dc0_f
    a1 = np.maximum(
        np.minimum(
            np.float32(0.5) * np.minimum(v_scaled, np.float32(1.0)),
            np.float32(1.0) - v,
        ),
        np.float32(0.0),
    )
    a2 = np.maximum(
        np.minimum(np.float32(0.125) * v_scaled, np.float32(0.5) - v),
        np.float32(0.0),
    )
    u2 = u * u
    out = v + (a1 * u) * c1 + (a2 * (u2 * u2)) * c2
    return out.astype(np.float32)


def apply_dynamic_mask(
    pixel_value: np.ndarray,
    mask_triads: float,
    smoothness: float = 0.0,
    mitigation: float = 1.0,
) -> np.ndarray:
    """Shader dynamic: harmonic aperture grille with per-channel harmonic bloom
    blending and DC-preserving Gaussian smoothness, matching apply_dynamic_mask
    in slang-shaders/shaders/mask.inc.
    """
    out_width = pixel_value.shape[1]

    def smoothstep(a: float, b: float, x: float) -> float:
        t = np.clip((x - a) / (b - a), 0.0, 1.0)
        return float(t * t * (3.0 - 2.0 * t))

    p = out_width / mask_triads
    t1 = smoothstep(2.0, 3.0, p)
    t2 = smoothstep(4.0, 5.0, p)
    dc0 = 1.0 - 0.5 * t1 - 0.125 * t2
    dc_base = 0.5 - 0.125 * t2
    dc_knee = dc0 * (1.0 - mitigation) + dc_base * mitigation
    cap_denom = t1 * (1.0 - mitigation) + mitigation
    cap_scale = (t1 / cap_denom) if cap_denom > 0.0 else 0.0

    # Align R, G, B phosphor centers at 1/6, 3/6, 5/6 of each triad.
    phase = 2.0 * np.pi * mask_triads * (np.arange(out_width) + 0.5) / out_width - np.pi / 3.0
    cs, sn = np.cos(phase), np.sin(phase)
    c1 = np.stack((cs, -0.5 * cs + 0.86602540378 * sn,
                   -0.5 * cs - 0.86602540378 * sn), axis=-1).astype(np.float32)
    c2 = (2.0 * c1 * c1 - 1.0).astype(np.float32)

    img = np.asarray(pixel_value, dtype=np.float32)
    dc0_f = np.float32(dc0)
    dc_knee_f = np.float32(dc_knee)
    cap_scale_f = np.float32(cap_scale)
    t1_f = np.float32(t1)
    t2_f = np.float32(t2)
    mit_f = np.float32(mitigation)

    v = img * (dc0_f * (np.float32(1.0) - mit_f) + mit_f)
    v_scaled = v / dc_knee_f
    a1 = np.maximum(
        np.minimum(
            np.float32(0.5) * t1_f * np.minimum(v_scaled, np.float32(1.0)),
            cap_scale_f * (np.float32(1.0) - v),
        ),
        np.float32(0.0),
    )
    a2 = np.maximum(
        np.minimum(np.float32(0.125) * t2_f * v_scaled, np.float32(0.5) - v),
        np.float32(0.0),
    )

    u = np.float32(1.0 - smoothness)
    u2 = u * u
    out = v + (a1 * u) * c1 + (a2 * (u2 * u2)) * c2
    return out.astype(np.float32)


apply_dynamic2_mask = apply_dynamic_mask


def generate_monochrome_mask(
    shape: tuple[int, ...],
    mask_pattern: int = -1,
    smoothness: float = 0.0,
    mask_triads: float = DEFAULT_MASK_TRIADS,
) -> tuple[np.ndarray, float]:
    """Static monochrome grille: WB, WWB, WWBB, WWWBB, WWWBBB, etc."""
    out_height, out_width = shape[:2]
    if mask_pattern == -1:
        period = max(resolve_auto_mask_width(out_width, mask_triads), 2)
    elif mask_pattern in (0, 1, 2, 3, 4):
        period = mask_pattern + 2
    else:
        raise AssertionError('Unhandled mask pattern')
    white_pixels = (period + 1) // 2
    dark_pixels = period - white_pixels
    row = np.where(np.arange(out_width) % period < white_pixels, 1.0, smoothness)
    mask = np.broadcast_to(row[None, :, None], (out_height, out_width, 3))
    coverage = period / (white_pixels + dark_pixels * smoothness)
    return mask.astype(np.float32), float(coverage)


def generate_additive_mask(shape: tuple[int, ...], mask_triads: float) -> tuple[np.ndarray, float]:
    out_height, out_width = shape[:2]
    field_out = np.empty((out_height, out_width, 3), dtype=np.float32)
    additive_mask_fragment(field_out, mask_triads)

    if mask_triads * 4 < out_width:
        mask_coverage = 3.0
    elif mask_triads * 2 < out_width:
        mask_coverage = 2.0
    else:
        mask_coverage = 1.0

    return field_out, mask_coverage


@ti.kernel
def additive_mask_fragment(field_out: ti.types.ndarray(dtype=tm.vec3, ndim=2), mask_triads: float):
    (out_height, out_width) = field_out.shape
    OutputSize = tm.vec4(out_width, out_height, 1 / out_width, 1 / out_height)
    for y, x in field_out:
        vTexCoord = tm.vec2((x + 0.5) / out_width, (y + 0.5) / out_height)
        field_out[y, x] = additive_mask_taichi(vTexCoord, OutputSize, mask_triads)
    return


@ti.func
def additive_mask_taichi(vTexCoord: tm.vec2, OutputSize: tm.vec4, mask_triads: float) -> tm.vec3:
    offset = tm.vec3(0.0, -1 / (3 * mask_triads), -2 / (3 * mask_triads))
    half = OutputSize.z * 0.5
    x = vTexCoord.x
    mask = tm.vec3(1.0, 1.0, 1.0)
    if mask_triads * 4 < OutputSize.x:  # XXX
        # Area under offset
        mask = (1.0 / 3.0 + 0.080163) * OutputSize.z
        # Area under first harmonic
        right = tm.sin(2 * np.pi * mask_triads * (x + offset + half))
        left = tm.sin(2 * np.pi * mask_triads * (x + offset - half))
        mask += 0.5513288954217920 * (right - left) / (2 * np.pi * mask_triads)
        # Area under second harmonic
        right = tm.sin(4 * np.pi * mask_triads * (x + offset + half))
        left = tm.sin(4 * np.pi * mask_triads * (x + offset - half))
        mask += 0.2756644477108960 * (right - left) / (4 * np.pi * mask_triads)
        mask /= (1.24049 * OutputSize.z)
    elif mask_triads * 2 < OutputSize.x:
        mask = 0.5 * OutputSize.z + 0.5 * \
                (tm.sin(2 * np.pi * mask_triads * (x + offset + half)) - \
                tm.sin(2 * np.pi * mask_triads * (x + offset - half))) / (2 * np.pi * mask_triads)
        mask /= OutputSize.z

    return tm.clamp(mask, 0.0, 1.0)


def generate_additive2_mask(shape: tuple[int, ...], mask_triads: float) -> tuple[np.ndarray, float]:
    out_height, out_width = shape[:2]
    field_out = np.empty((out_height, out_width, 3), dtype=np.float32)
    additive2_mask_fragment(field_out, mask_triads)

    def smoothstep(a, b, x):
        # Scale, bias and saturate x to 0..1 range
        x = np.clip((x - a) / (b - a), 0.0, 1.0)
        # Evaluate polynomial
        return x * x * (3.0 - 2.0 * x)

    mask_coverage = 1.0 / (0.5 - smoothstep(4.0, 5.0, (out_width / mask_triads)) / 8.0)

    return field_out, mask_coverage


@ti.kernel
def additive2_mask_fragment(field_out: ti.types.ndarray(dtype=tm.vec3, ndim=2), mask_triads: float):
    (out_height, out_width) = field_out.shape
    OutputSize = tm.vec4(out_width, out_height, 1 / out_width, 1 / out_height)
    for y, x in field_out:
        vTexCoord = tm.vec2((x + 0.5) / out_width, (y + 0.5) / out_height)
        field_out[y, x] = additive2_mask_taichi(vTexCoord, OutputSize, mask_triads)
    return


@ti.func
def additive2_mask_taichi(vTexCoord: tm.vec2, OutputSize: tm.vec4, mask_triads: float) -> tm.vec3:
    x = vTexCoord.x

    P = 1.0 / mask_triads
    phase = 2.0 * tm.pi * x / P

    cs = tm.cos(phase)
    sn = tm.sin(phase)

    c1 = tm.vec3(
        cs,
        -0.5 * cs + 0.86602540378 * sn,
        -0.5 * cs - 0.86602540378 * sn
    );

    # cos(2*theta) = 2*cos(theta)^2 - 1
    c2 = 2.0 * c1 * c1 - 1.0

    # Enable the second harmonic as it becomes sufficiently separated from Nyquist.
    t = tm.smoothstep(4.0, 5.0, (OutputSize.x / mask_triads))

    # Pixel integration attenuates each harmonic.
    a1 = 0.5 * tm.sin(tm.pi * 1.0 / (OutputSize.x / mask_triads)) / (tm.pi * 1.0 / (OutputSize.x / mask_triads))
    a2 = 0.125 * t * tm.sin(tm.pi * 2.0 / (OutputSize.x / mask_triads)) / (tm.pi * 2.0 / (OutputSize.x / mask_triads))

    return tm.vec3(0.5 - 0.125 * t) + a1 * c1 + a2 * c2;


def generate_tiled_mask(shape: tuple[int, ...], mask_type: str, mask_triads: float) -> tuple[np.ndarray, float]:
    if mask_type == 'aperture':
        mask_tile = imread('mask-aperture.png')[:, :, 0:3].astype(np.float32) / 255.0
    elif mask_type == 'slot':
        mask_tile = imread('mask-slot.png')[:, :, 0:3].astype(np.float32) / 255.0
    else:
        raise AssertionError(f'Unhandled mask type: {mask_type}')
    mask_coverage = float(1.0 / np.average(mask_tile))
    out_height, out_width = shape[:2]
    mask = generate_mask(mask_tile, (out_height, out_width, 3), mask_triads)
    return mask.astype(np.float32), mask_coverage


def generate_mask(mask, out_shape, triads: float):
    (mask_height, mask_width, mask_planes) = mask.shape
    (out_height, out_width, out_planes) = out_shape
    scale = mask_width / 2 * triads / out_width
    print("scale: {}".format(scale))
    field_in = np.ascontiguousarray(mask, dtype=np.float32)
    field_out = np.empty((out_width, mask_height, 3), dtype=np.float32)
    lanczos3_downscale(field_in, field_out, scale)
    field_in = field_out
    field_out = np.empty((out_height, out_width, 3), dtype=np.float32)
    lanczos3_downscale(field_in, field_out, scale)
    return field_out


@ti.kernel
def lanczos3_downscale(
    field_in: ti.types.ndarray(dtype=tm.vec3, ndim=2),
    field_out: ti.types.ndarray(dtype=tm.vec3, ndim=2),
    scale: float,
):
    (in_height, in_width) = field_in.shape
    (out_height, out_width) = field_out.shape
    SourceSize = tm.vec4(in_width, in_height, 1 / in_width, 1 / in_height)
    OutputSize = tm.vec4(out_width, out_height, 1 / out_width, 1 / out_height)
    for y, x in field_out:
        vTexCoord = tm.vec2((x + 0.5) / out_width, (y + 0.5) / out_height)
        field_out[y, x] = lanczos3_taichi(vTexCoord, field_in, SourceSize, OutputSize, scale)
    return


@ti.func
def lanczos3_taichi(vTexCoord: tm.vec2, Source: ti.template(), SourceSize: tm.vec4, OutputSize: tm.vec4, scale: float) -> tm.vec3:
    kernel_size = 3  # 1, 2, or 3
    x_pos = vTexCoord.y * OutputSize.y * scale
    y_pos = int(tm.floor(vTexCoord.x * SourceSize.y))
    weight_sum = 0.0
    value = tm.vec3(0.0)
    for x in range(int(tm.round(x_pos - kernel_size * scale)), int(tm.round(x_pos + kernel_size * scale))):  # TODO bounds? round to int
        distance_x = (x_pos - x - 0.5) / scale
        assert abs(distance_x) <= kernel_size
        weight = 1.0 if distance_x == 0.0 else \
            (kernel_size * tm.sin(np.pi * distance_x) * tm.sin(np.pi * distance_x / kernel_size)) / (np.pi * np.pi * distance_x * distance_x)
        weight_sum += weight
        value += weight * texelFetchRepeat(Source, tm.ivec2(x, y_pos))
    return value / weight_sum


def apply_mask(
    img: np.ndarray,
    mask_type: str,
    mask_pattern: int = -1,
    tiled_mask_type: str = 'slot',
    mask_triads: float = DEFAULT_MASK_TRIADS,
    mask_amount: float = 1.0,
    *,
    mask_mitigation: float = None,
    mask_smoothness: float = 0.0,
) -> np.ndarray:
    if mask_type in (None, 'none', 'disabled', False):
        return img

    mitigation = mask_mitigation if mask_mitigation is not None else mask_amount
    shape = img.shape[:2]

    if mask_type == 'subpixel':
        mask, coverage = generate_subpixel_mask(shape, mask_pattern, mask_triads)
    elif mask_type == 'rgb':
        return apply_rgb_mask(img, mask_pattern, mask_smoothness, mitigation, mask_triads)
    elif mask_type in ('dynamic', 'dynamic2'):
        return apply_dynamic_mask(img, mask_triads, mask_smoothness, mitigation)
    elif mask_type == 'bandlimit':
        mask, coverage = generate_bandlimit_mask(shape, mask_triads, mask_smoothness)
    elif mask_type == 'monochrome':
        mask, coverage = generate_monochrome_mask(shape, mask_pattern, mask_smoothness, mask_triads)
    elif mask_type == 'coverage':
        mask, coverage = generate_coverage_mask(shape, mask_triads)
    elif mask_type == 'additive':
        mask, coverage = generate_additive_mask(shape, mask_triads)
    elif mask_type == 'additive2':
        mask, coverage = generate_additive2_mask(shape, mask_triads)
    elif mask_type == 'tiled':
        mask, coverage = generate_tiled_mask(shape, tiled_mask_type, mask_triads)
    else:
        raise ValueError(
            f"Unknown mask type: {mask_type}. Supported types: 'rgb', 'dynamic'/'dynamic2', 'bandlimit', 'subpixel', 'monochrome', 'coverage', 'additive', 'additive2', 'tiled', 'none'."
        )

    return blend_mask(mask, img, coverage, mitigation)
