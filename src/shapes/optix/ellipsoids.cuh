#pragma once

#include <math.h>
#include <mitsuba/render/optix/common.h>
#include <mitsuba/render/optix/math.cuh>

/// Mirror of the transmittance-related \ref RayFlags bits (interaction.h).
enum MiEllipsoidsRayFlags : unsigned int {
    MiStochasticEllipsoids    = 0x1000,
    MiTransmittanceEllipsoids = 0x2000,
    MiSampleEllipsoids        = 0x4000,
    MiCollectEllipsoids       = 0x8000,
    // !!! KEEP IN SYNC WITH interaction.h !!!
};

struct OptixEllipsoidsData {
    float* extents;
    float* data;
    /// Per-primitive opacities/omegas for any-hit transmittance queries
    /// (may be nullptr when the shape carries no such attribute).
    float* opacities;
    float* omegas;
    /// Triangles per shell instance (EllipsoidsMesh); 1 for analytic shells.
    unsigned int subprimitive_count;
    // group consecutive gaussian supports under one acceleration primitive.
    unsigned int primitives_per_column = 1;
    unsigned int primitive_count = 0;
    // factors are packed per group as (x, z, sx, sz, angle) and (y, sy, weight).
    unsigned int fgc_xz_count = 0;
    unsigned int fgc_y_count = 0;
    const float *fgc_xz = nullptr;
    const float *fgc_y = nullptr;
    const float *fgc_grid = nullptr;
    unsigned int fgc_primitive_offset = 0;
    bool fgc_delta_tracking = false;
    bool fgc_mixture_sampling = false;
    const float *fgc_lut_bounds = nullptr;

#ifdef __CUDACC__
    DEVICE Vector3f center(unsigned int index) const {
        return Vector3f::load(&data[index * 10]);
    }

    DEVICE Vector3f scale(unsigned int index) const {
        return Vector3f::load(&data[index * 10 + 3]);
    }

    DEVICE Matrix3f rotation(unsigned int index) const {
        auto q = Vector4f::load(&data[index * 10 + 6]);
        q = q * SqrtTwo;
        float xx = q.x() * q.x(), yy = q.y() * q.y(), zz = q.z() * q.z(),
              xy = q.x() * q.y(), xz = q.x() * q.z(), yz = q.y() * q.z(),
              xw = q.x() * q.w(), yw = q.y() * q.w(), zw = q.z() * q.w();
        auto m = Matrix3f(); // Already transposed
        m[0] = Vector3f(1.f - (yy + zz), xy - zw, xz + yw);
        m[1] = Vector3f(xy + zw, 1.f - (xx + zz), yz - xw);
        m[2] = Vector3f(xz - yw,  yz + xw, 1.f - (xx + yy));
        return m;
    }
#endif
};

#ifdef __CUDACC__
// evaluate the normalized axial mixture of an fgc group at a world-space y.
DEVICE float fgc_y_density(const OptixEllipsoidsData &ellipsoid, unsigned int group_index, float y) {
    const float *factors = ellipsoid.fgc_y + size_t(group_index) * ellipsoid.fgc_y_count * 3;
    constexpr float inv_sqrt_two_pi = 0.3989422804014327f;
    float density = 0.f;

    // add the weighted density of each overlapping axial gaussian.
    for (unsigned int k = 0; k < ellipsoid.fgc_y_count; ++k, factors += 3) {
        float scale = factors[1];
        float offset = (y - factors[0]) / scale;
        density += factors[2] * (inv_sqrt_two_pi / scale) * expf(-0.5f * offset * offset);
    }
    return density;
}

// reuse the same support test for grouped traversal and per-gaussian hits.
DEVICE bool ellipsoid_support_hit(const OptixEllipsoidsData &ellipsoid, unsigned int prim_index,
                                  const Ray3f &ray, bool include_interior, float &t, unsigned int &hit_kind) {
    Vector3f center = ellipsoid.center(prim_index);
    Vector3f scale = ellipsoid.scale(prim_index) * ellipsoid.extents[prim_index];
    Matrix3f rotation = ellipsoid.rotation(prim_index);
    Vector3f o = rotation.transposed_prod(ray.o - center) / scale;
    Vector3f d = rotation.transposed_prod(ray.d) / scale;

    // project onto the closest plane without magnifying small-scale rays.
    float plane_t = dot(-o, d) / squared_norm(d);
    Vector3f plane_p = o + d * plane_t;
    float near_t, far_t;
    bool solution_found = solve_quadratic(squared_norm(d), 2.f * dot(plane_p, d), squared_norm(plane_p) - 1.f, near_t, far_t);
    near_t += plane_t;
    far_t += plane_t;

    // expose containing supports only to coverage and sampling queries.
    if (include_interior && solution_found && near_t < 0.f && far_t >= 0.f) {
        t = fmaxf(fminf(far_t, ray.maxt * (1.f - 1e-6f)), 0.f);
        hit_kind = OPTIX_HIT_KIND_TRIANGLE_BACK_FACE;
        return true;
    }
    t = near_t;
    hit_kind = OPTIX_HIT_KIND_TRIANGLE_FRONT_FACE;
    return solution_found && near_t >= 0.f && near_t <= ray.maxt && far_t >= 0.f;
}

DEVICE bool clip_fgc_grid(const float *grid, const Ray3f &ray, float &t, float &stop);

extern "C" __global__ void __intersection__ellipsoids() {
    const OptixHitGroupData *sbt_data = (OptixHitGroupData *) optixGetSbtDataPointer();
    const OptixEllipsoidsData &ellipsoid = *((const OptixEllipsoidsData *) sbt_data->data);
    Ray3f ray = get_ray();
    // report one event per nonempty ray segment inside a lut box.
    if (ellipsoid.fgc_lut_bounds) {
        const float *bounds = ellipsoid.fgc_lut_bounds + size_t(optixGetPrimitiveIndex()) * 6;
        float near_t = optixGetRayTmin(), far_t = ray.maxt;
        if (clip_fgc_grid(bounds, ray, near_t, far_t))
            optixReportIntersection(near_t, OPTIX_HIT_KIND_TRIANGLE_FRONT_FACE, 0u, 0u);
        return;
    }
    unsigned int count = ellipsoid.primitives_per_column;
    unsigned int first = optixGetPrimitiveIndex() * count;
    bool include_interior = (optixGetRayFlags() & OPTIX_RAY_FLAG_ENFORCE_ANYHIT) != 0;
    bool grouped_anyhit = count > 1 && !(optixGetRayFlags() & OPTIX_RAY_FLAG_DISABLE_ANYHIT);

    // report one group event for any-hit and individual ids for closest-hit.
    for (unsigned int k = 0; k < count; ++k) {
        unsigned int prim_index = first + k;
        float t;
        unsigned int hit_kind;
        if (ellipsoid_support_hit(ellipsoid, prim_index, ray, include_interior, t, hit_kind)) {
            optixReportIntersection(t, hit_kind, prim_index, __float_as_uint(ray.maxt));
            if (grouped_anyhit)
                return;
        }
    }
}

// -----------------------------------------------------------------------
//  Any-hit transmittance machinery (see Scene::ray_transmittance_ellipsoids)
// -----------------------------------------------------------------------

/// PCG-style integer hash -> uniform float in [0, 1)
DEVICE float pcg_uniform(unsigned int v) {
    unsigned int state = v * 747796405u + 2891336453u;
    unsigned int word  = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    word = (word >> 22u) ^ word;
    return (float) word * (1.0f / 4294967296.0f);
}

/**
 * Analytic full-line signed optical depth of one Gaussian/Gabor primitive
 * along the current world ray. Matches the full-range branch of the Python
 * kernels (gfields.integrators.common.density_integral):
 *
 *     tau = opacity * J * exp(-0.5 (C - B^2 + w^2)) * cos(D - w B)
 *           / (2 pi sx sy sz)
 *
 * with the ray reduced to standardized coordinates (J the unit-speed
 * Jacobian). Pure Gaussians are the omega = 0 special case (cos -> 1).
 */
DEVICE float ellipsoid_projected_optical_depth(const OptixEllipsoidsData &e, unsigned int prim_index,
                                               const Vector3f &p, const Vector3f &d, const Vector3f &scale,
                                               float direction_squared) {
    float J = 1.f / sqrtf(direction_squared);
    Vector3f w = d * J;

    float B = dot(w, p);
    float C = dot(p, p);

    float om    = e.omegas ? e.omegas[prim_index] : 0.f;
    float omega = om * (w.x() + w.y() + w.z());
    float D     = om * (p.x() + p.y() + p.z());

    float opacity = e.opacities ? e.opacities[prim_index] : 1.f;

    return opacity * J * expf(-0.5f * (C - B * B + omega * omega))
                   * cosf(D - omega * B)
                   / (TwoPi * scale.x() * scale.y() * scale.z());
}

DEVICE float ellipsoid_fullline_optical_depth(const OptixEllipsoidsData &e, unsigned int prim_index) {
    // project a general ellipsoid before evaluating its optical depth.
    Vector3f center = e.center(prim_index), scale = e.scale(prim_index);
    Matrix3f rotation = e.rotation(prim_index);
    float3 ro = optixGetWorldRayOrigin(), rd = optixGetWorldRayDirection();
    Vector3f p = rotation.transposed_prod(Vector3f(ro.x, ro.y, ro.z) - center) / scale;
    Vector3f d = rotation.transposed_prod(Vector3f(rd.x, rd.y, rd.z)) / scale;
    return ellipsoid_projected_optical_depth(e, prim_index, p, d, scale, squared_norm(d));
}

/**
 * Any-hit handler for ellipsoid primitives (called from
 * __anyhit__transmittance in optix_rt.cu). Two modes, selected by the
 * Mitsuba ray-flag bits carried in payload 0:
 *
 *  - TransmittanceEllipsoids: add the primitive's analytic signed optical
 *    depth to the float accumulator in payload 2, then ignore the hit
 *    (deterministic, order-independent: one traversal returns sum tau_i).
 *
 *  - StochasticEllipsoids: Bernoulli-test the primitive with survival
 *    probability min(1, exp(-tau)); the RNG is a stateless hash of the
 *    per-ray seed (payload 1) and the primitive index, so each primitive is
 *    tested independently and traversal order does not matter. Accepting
 *    the hit (absorption) terminates traversal via
 *    OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT at the trace call.
 *
 * The shell mesh is back-face culled, so each primitive triggers exactly one
 * any-hit invocation (its front-face entry) per traversal. Rays that start
 * inside a shell miss that primitive, mirroring the walk-based integrators;
 * callers handle vertex-enclosing primitives analytically.
 */
DEVICE bool apply_ellipsoid_optical_depth(float tau, unsigned int prim_index, unsigned int mi_ray_flags) {
    if (mi_ray_flags & MiTransmittanceEllipsoids) {
        float acc = __uint_as_float(optixGetPayload_2());
        optixSetPayload_2(__float_as_uint(acc + tau));
        return false;
    }

    // Stochastic Bernoulli test. Net-amplifying signed primitives (tau < 0)
    // survive with probability one (their exp(-tau) > 1 residual is the
    // callers' residual_weight_clamp convention).
    float p_survive = expf(-fmaxf(tau, 0.f));
    unsigned int seed = optixGetPayload_1();
    float u = pcg_uniform(seed ^ (prim_index * 0x9E3779B9u));
    // let the outer handler ignore once after every child has contributed.
    return u >= p_survive;
}

DEVICE bool transmittance_anyhit_ellipsoids(void* data, unsigned int index, unsigned int mi_ray_flags) {
    // map legacy mesh triangles to their corresponding ellipsoids.
    const OptixEllipsoidsData &e = *((const OptixEllipsoidsData *) data);
    unsigned int primitive = index / e.subprimitive_count;
    float tau = ellipsoid_fullline_optical_depth(e, primitive);
    return apply_ellipsoid_optical_depth(tau, primitive, mi_ray_flags);
}

DEVICE bool transmittance_fgc_factor_mesh(const OptixEllipsoidsData &e, unsigned int triangle,
                                          unsigned int mi_ray_flags, const Ray3f &ray) {
    // normalize the shadow ray in the shared xz ellipse once.
    unsigned int first = (triangle / e.subprimitive_count) * e.fgc_y_count;
    Vector3f center = e.center(first), scale = e.scale(first);
    Matrix3f rotation = e.rotation(first);
    Vector3f p = rotation.transposed_prod(Vector3f(ray.o.x() - center.x(), 0.f, ray.o.z() - center.z())) / scale;
    Vector3f d = rotation.transposed_prod(Vector3f(ray.d.x(), 0.f, ray.d.z())) / scale;

    // reject box corners using the largest child extent and the closest xz point on the segment.
    float extent = 0.f;
    for (unsigned int k = 0; k < e.fgc_y_count; ++k)
        extent = fmaxf(extent, e.extents[first + k]);
    float xz_direction_squared = squared_norm(d);
    float xz_t = xz_direction_squared > 0.f ? fminf(fmaxf(-dot(p, d) / xz_direction_squared, 0.f), ray.maxt) : 0.f;
    float xz_limit = extent * extent;
    if (squared_norm(p + d * xz_t) > xz_limit + 1e-6f * (squared_norm(p) + xz_limit))
        return false;

    // restore each child's y coordinate and test entry within the original shadow segment.
    for (unsigned int k = 0; k < e.fgc_y_count; ++k) {
        unsigned int child = first + k;
        scale.y() = e.scale(child).y();
        p.y() = (ray.o.y() - e.center(child).y()) / scale.y();
        d.y() = ray.d.y() / scale.y();
        float direction_squared = squared_norm(d);
        float t = fminf(fmaxf(-dot(p, d) / direction_squared, 0.f), ray.maxt);
        float limit = e.extents[child] * e.extents[child];
        float origin_squared = squared_norm(p), closest_squared = squared_norm(p + d * t);
        float tolerance = 1e-6f * (origin_squared + limit);
        if (origin_squared < limit - tolerance || closest_squared > limit + tolerance)
            continue;

        // keep the original root test near the origin or a grazing support boundary.
        if (origin_squared <= limit + tolerance || closest_squared >= limit - tolerance) {
            float entry;
            unsigned int hit_kind;
            if (!ellipsoid_support_hit(e, child, ray, false, entry, hit_kind))
                continue;
        }
        float tau = ellipsoid_projected_optical_depth(e, child, p, d, scale, direction_squared);
        if (apply_ellipsoid_optical_depth(tau, child + e.fgc_primitive_offset, mi_ray_flags))
            return true;
    }
    return false;
}

// sample the unchanged full gaussian envelope from the projected ray coefficients.
DEVICE void sample_projected_gaussian(const OptixHitGroupData *sbt_data, unsigned int prim_index,
                                      float ray_scale, float offset, float mass, unsigned int primitive_offset = 0) {
    if (!(mass > 0.f) || !isfinite(mass))
        return;
    float t_start = __uint_as_float(optixGetPayload_5());
    float t0 = fmaxf(t_start / ray_scale, 0.f);
    float t_best = __uint_as_float(optixGetPayload_2());

    // reuse the per-primitive random sequence across traversal paths.
    unsigned int seed = optixGetPayload_1();
    float u = pcg_uniform(seed ^ ((prim_index + primitive_offset) * 0x9E3779B9u));
    float chi = -logf(fmaxf(1.f - u, 1e-38f));

    // reject exhausted mass and invert the cumulative optical depth.
    constexpr float sqrt_half = 0.7071067811865476f;
    float arg = erff(sqrt_half * (t0 + offset)) + 2.f * chi / mass;
    if (!(arg < 1.f))
        return;
    float t = ray_scale * (sqrtf(2.f) * erfinvf(arg) - offset);

    // keep the same minimum-distance and primitive-id payloads.
    if (t < t_best) {
        optixSetPayload_2(__float_as_uint(t));
        optixSetPayload_3(sbt_data->shape_registry_id);
        optixSetPayload_4(prim_index);
    }
}

/**
 * Any-hit handler for the SampleEllipsoids distance-sampling queries
 * (Scene::ray_sample_ellipsoids). Each intersected primitive draws its
 * closed-form inverse-CDF free flight over the kernel's full unbounded
 * support (the extent shell only serves as the BVH proxy that discovers
 * the primitive; its clipped tail mass is negligible at >= 3 sigma) with
 * a stateless per-primitive RNG, and min-folds the result: the minimum
 * over independent per-primitive flights is exactly one free flight of
 * the (envelope) mixture, so traversal order does not matter. Payload
 * layout:
 *
 *   payload 0 (in)     Mitsuba ray flags
 *   payload 1 (in)     per-ray RNG seed
 *   payload 2 (in/out) float bits of the running minimum flight (world t
 *                      from the ray origin; +inf when no collision)
 *   payload 3 (out)    shape registry id of the winning primitive
 *   payload 4 (out)    primitive index of the winning primitive
 *   payload 5 (in)     float bits of the restart distance t_start (world
 *                      units): flights are drawn conditioned on survival
 *                      past it (0 for a fresh query)
 *
 * For Gabor primitives the flight is drawn from the *Gaussian envelope*
 * (the |cos| <= 1 modulation is majorized away); the caller runs the
 * decomposition-tracking acceptance test at the returned tentative
 * collision. For pure Gaussians the envelope is the kernel itself and the
 * sample is exact. The query traces with ENFORCE_ANYHIT and no back-face
 * culling, so primitives containing the ray origin are visible too
 * (interior-hit reporting for analytic shells, back faces for mesh
 * shells); every flight starts at max(t_start, 0) and integrates the
 * remaining unbounded mass. Mesh shells ahead of the origin fire twice
 * (front + back); both invocations compute the identical flight from the
 * stateless per-primitive hash, so the min-fold is idempotent (the
 * duplicate is skipped early as an optimization).
 */
DEVICE void sample_anyhit_ellipsoids(const OptixHitGroupData *sbt_data,
                                     unsigned int prim_index, bool backfacing) {
    const OptixEllipsoidsData &e = *((const OptixEllipsoidsData *) sbt_data->data);
    if (e.subprimitive_count > 1)
        prim_index /= e.subprimitive_count;

    Vector3f center   = e.center(prim_index);
    Vector3f scale    = e.scale(prim_index);
    Matrix3f rotation = e.rotation(prim_index);

    float3 ro = optixGetWorldRayOrigin();
    float3 rd = optixGetWorldRayDirection();
    Vector3f o(ro.x, ro.y, ro.z), d(rd.x, rd.y, rd.z);

    // Standardized (unit-covariance) frame anchored at the ray origin.
    Vector3f w = rotation.transposed_prod(d) / scale;
    Vector3f p = rotation.transposed_prod(o - center) / scale;
    float J = 1.f / norm(w);
    w = w * J;
    float B = dot(w, p);
    float C = dot(p, p);

    // Mesh shells fire twice without back-face culling (front entry + back
    // exit). The back-face invocation is only meaningful when the ray
    // starts inside this primitive's shell (no front face fires then);
    // otherwise it duplicates the front-face one -- skip before the
    // transcendentals. The shell roots are used for nothing else: flights
    // integrate the kernel's full unbounded support.
    if (backfacing) {
        float ext  = e.extents[prim_index];
        float disc = B * B - C + ext * ext;
        float t_near = -B - sqrtf(fmaxf(disc, 0.f));
        if (!(t_near < 0.f)) {
            return;
        }
    }

    // pass the full-line envelope mass and projected origin to the sampler.
    float opacity = e.opacities ? e.opacities[prim_index] : 1.f;
    float A = opacity * J * expf(-0.5f * (C - B * B))
                      / (TwoPi * scale.x() * scale.y() * scale.z());
    sample_projected_gaussian(sbt_data, prim_index, J, B, A);
}

// test the closest point on the query segment in the gaussian's local coordinates.
DEVICE bool fgc_sampling_support_hit(const OptixEllipsoidsData &e, unsigned int child_index, const Ray3f &ray,
                                     const Vector3f &origin, const Vector3f &direction, float direction_squared) {
    float extent = e.extents[child_index];
    float extent_squared = extent * extent;
    float t = fminf(fmaxf(-dot(origin, direction) / direction_squared, 0.f), ray.maxt);
    float distance_squared = squared_norm(origin + direction * t);
    float tolerance = 1e-6f * (squared_norm(origin) + extent_squared);

    // use the previous root test around numerically ambiguous support boundaries.
    if (distance_squared > extent_squared + tolerance)
        return false;
    if (distance_squared < extent_squared - tolerance)
        return true;
    float hit_t;
    unsigned int hit_kind;
    return ellipsoid_support_hit(e, child_index, ray, true, hit_t, hit_kind);
}

// evaluate one child using already projected and scaled ray coordinates.
DEVICE void sample_fgc_projected_child(const OptixHitGroupData *sbt_data, const OptixEllipsoidsData &e,
                                       unsigned int child, const Ray3f &ray, const Vector3f &origin,
                                       const Vector3f &direction, const Vector3f &scale) {
    float direction_squared = squared_norm(direction);
    if (!fgc_sampling_support_hit(e, child, ray, origin, direction, direction_squared))
        return;
    float ray_scale = 1.f / sqrtf(direction_squared);
    float offset = dot(direction * ray_scale, origin);
    float opacity = e.opacities ? e.opacities[child] : 1.f;
    float mass = opacity * ray_scale * expf(-0.5f * (squared_norm(origin) - offset * offset))
                 / (TwoPi * scale.x() * scale.y() * scale.z());
    sample_projected_gaussian(sbt_data, child, ray_scale, offset, mass, e.fgc_primitive_offset);
}

// one closed triangle shell covers the y children of a shared xz factor.
DEVICE void sample_fgc_factor_mesh(const OptixHitGroupData *sbt_data, const OptixEllipsoidsData &e,
                                   unsigned int triangle, const Ray3f &ray) {
    unsigned int first = (triangle / e.subprimitive_count) * e.fgc_y_count;
    Vector3f center = e.center(first), scale = e.scale(first);
    Matrix3f rotation = e.rotation(first);
    Vector3f origin = rotation.transposed_prod(Vector3f(ray.o.x() - center.x(), 0.f, ray.o.z() - center.z())) / scale;
    Vector3f direction = rotation.transposed_prod(Vector3f(ray.d.x(), 0.f, ray.d.z())) / scale;
    for (unsigned int k = 0; k < e.fgc_y_count; ++k) {
        unsigned int child = first + k;
        scale.y() = e.scale(child).y();
        origin.y() = (ray.o.y() - e.center(child).y()) / scale.y();
        direction.y() = ray.d.y() / scale.y();
        sample_fgc_projected_child(sbt_data, e, child, ray, origin, direction, scale);
    }
}

struct FgcRayGaussian {
    float mean, inv_width, half_mass, start_erf;
};

DEVICE float fgc_mixture_optical_depth(const FgcRayGaussian (&terms)[4], float t) {
    float tau = 0.f;
    #pragma unroll
    for (unsigned int k = 0; k < 4; ++k) {
        const FgcRayGaussian &term = terms[k];
        if (term.half_mass > 0.f)
            tau += term.half_mass * (erff((t - term.mean) * term.inv_width) - term.start_erf);
    }
    return tau;
}

DEVICE void sample_fgc_factor_mixture(const OptixHitGroupData *sbt_data, const OptixEllipsoidsData &e,
                                     unsigned int triangle, const Ray3f &ray) {
    // start with one shared xz projection and the active ray interval.
    float start = fmaxf(__uint_as_float(optixGetPayload_5()), 0.f);
    float stop = fminf(ray.maxt, __uint_as_float(optixGetPayload_2()));
    if (!(start < stop))
        return;
    unsigned int first = (triangle / e.subprimitive_count) * e.fgc_y_count;
    Vector3f center = e.center(first), scale = e.scale(first);
    Matrix3f rotation = e.rotation(first);
    Vector3f p = rotation.transposed_prod(Vector3f(ray.o.x() - center.x(), 0.f, ray.o.z() - center.z())) / scale;
    Vector3f d = rotation.transposed_prod(Vector3f(ray.d.x(), 0.f, ray.d.z())) / scale;

    // project each eligible child onto t; the finite shell only discovers the full gaussian.
    constexpr float inv_sqrt_two = 0.7071067811865476f;
    FgcRayGaussian terms[4] = {};
    float left_tail = CUDART_INF_F, right_tail = -CUDART_INF_F;
    unsigned int eligible = 0, last = 0;
    #pragma unroll
    for (unsigned int k = 0; k < 4; ++k) {
        if (k >= e.fgc_y_count)
            continue;
        unsigned int child = first + k;
        scale.y() = e.scale(child).y();
        p.y() = (ray.o.y() - e.center(child).y()) / scale.y();
        d.y() = ray.d.y() / scale.y();
        float a = squared_norm(d);
        if (!fgc_sampling_support_hit(e, child, ray, p, d, a))
            continue;

        float sigma = 1.f / sqrtf(a), offset = dot(d * sigma, p);
        float opacity = e.opacities ? e.opacities[child] : 1.f;
        float mass = opacity * sigma * expf(-0.5f * (squared_norm(p) - offset * offset))
                     / (TwoPi * scale.x() * scale.y() * scale.z());
        if (!(mass > 0.f) || !isfinite(mass))
            continue;
        float mean = -offset * sigma, inv_width = inv_sqrt_two / sigma;
        terms[k] = {mean, inv_width, 0.5f * mass, erff((start - mean) * inv_width)};
        // beyond eight standard deviations erf is saturated in float32.
        left_tail = fminf(left_tail, mean - 8.f * sigma);
        right_tail = fmaxf(right_tail, mean + 8.f * sigma);
        ++eligible;
        last = k;
    }
    if (!eligible)
        return;
    if (eligible == 1) {
        const FgcRayGaussian &term = terms[last];
        float sigma = inv_sqrt_two / term.inv_width;
        sample_projected_gaussian(sbt_data, first + last, sigma, -term.mean / sigma,
                                  2.f * term.half_mass, e.fgc_primitive_offset);
        return;
    }

    // sample one exponential threshold and solve the monotone sum of child cdfs.
    unsigned int state = optixGetPayload_1() ^ ((first + e.fgc_primitive_offset) * 0x85EBCA6Bu) ^ 0x510E527Fu;
    float chi = -logf(fmaxf(1.f - pcg_uniform(state), 1e-38f));
    float lo = fmaxf(start, left_tail), hi = fminf(stop, right_tail);
    if (!(lo < hi) || !(chi < fgc_mixture_optical_depth(terms, hi)))
        return;
    for (unsigned int i = 0; i < 22; ++i) {
        float mid = lo + 0.5f * (hi - lo);
        if (mid <= lo || mid >= hi)
            break;
        if (fgc_mixture_optical_depth(terms, mid) < chi)
            lo = mid;
        else
            hi = mid;
    }
    if (!(hi < stop))
        return;

    // projected densities give the same child probabilities as the y factors alone.
    float log_pdf[4], peak = -CUDART_INF_F;
    #pragma unroll
    for (unsigned int k = 0; k < 4; ++k) {
        const FgcRayGaussian &term = terms[k];
        float z = (hi - term.mean) * term.inv_width;
        log_pdf[k] = term.half_mass > 0.f ? logf(term.half_mass) + logf(term.inv_width) - z * z : -CUDART_INF_F;
        peak = fmaxf(peak, log_pdf[k]);
    }
    float total = 0.f;
    #pragma unroll
    for (unsigned int k = 0; k < 4; ++k) {
        log_pdf[k] = expf(log_pdf[k] - peak);
        total += log_pdf[k];
    }
    float threshold = total * pcg_uniform(state + 0x9E3779B9u);
    #pragma unroll
    for (unsigned int k = 0; k < 4; ++k) {
        threshold -= log_pdf[k];
        if (threshold < 0.f) {
            last = k;
            break;
        }
    }
    optixSetPayload_2(__float_as_uint(hi));
    optixSetPayload_3(sbt_data->shape_registry_id);
    optixSetPayload_4(first + last);
}

template <unsigned int max_y_count>
DEVICE bool sample_fgc_factor_delta_tracking(const OptixHitGroupData *sbt_data, const OptixEllipsoidsData &e,
                                            unsigned int triangle, const Ray3f &ray) {
    // project the ray onto the shared xz gaussian.
    unsigned int first = (triangle / e.subprimitive_count) * e.fgc_y_count;
    Vector3f center = e.center(first), scale = e.scale(first);
    Matrix3f rotation = e.rotation(first);
    Vector3f o = rotation.transposed_prod(Vector3f(ray.o.x() - center.x(), 0.f, ray.o.z() - center.z())) / scale;
    Vector3f d = rotation.transposed_prod(Vector3f(ray.d.x(), 0.f, ray.d.z())) / scale;
    float a = squared_norm(d);
    if (!(a > 1e-12f))
        return false;

    // retain the original finite-support discovery rule before sampling full gaussian tails.
    constexpr float inv_sqrt_two_pi = 0.3989422804014327f;
    float beta[max_y_count], alpha[max_y_count], weight[max_y_count];
    float low_y = CUDART_INF_F, high_y = -CUDART_INF_F;
    unsigned int eligible = 0;
    #pragma unroll
    for (unsigned int k = 0; k < max_y_count; ++k) {
        weight[k] = 0.f;
        if (k >= e.fgc_y_count)
            continue;
        unsigned int child = first + k;
        float y = e.center(child).y(), sy = e.scale(child).y();
        beta[k] = (ray.o.y() - y) / sy;
        alpha[k] = ray.d.y() / sy;
        o.y() = beta[k];
        d.y() = alpha[k];
        if (!fgc_sampling_support_hit(e, child, ray, o, d, squared_norm(d)))
            continue;
        float opacity = e.opacities ? e.opacities[child] : 1.f;
        weight[k] = opacity * inv_sqrt_two_pi / sy;
        if (weight[k] > 0.f) {
            ++eligible;
            low_y = fminf(low_y, y);
            high_y = fmaxf(high_y, y);
        }
    }
    if (eligible == 0)
        return true;
    if (eligible == 1)
        return false;

    // split the sampling interval near the middle of the eligible y centers.
    float start = fmaxf(__uint_as_float(optixGetPayload_5()), 0.f);
    float stop = fminf(ray.maxt, __uint_as_float(optixGetPayload_2()));
    float split = ray.d.y() == 0.f ? stop : (0.5f * (low_y + high_y) - ray.o.y()) / ray.d.y();
    if (!(split > start && split < stop))
        split = stop;

    // integrate the xz profile once and sample proposals in its erf coordinates.
    d.y() = o.y() = 0.f;
    float sigma = rsqrtf(a), mode = -dot(o, d) / a;
    float xz_mass = sigma * inv_sqrt_two_pi * expf(-0.5f * squared_norm(o + d * mode)) / (scale.x() * scale.z());
    float inv_width = 0.7071067811865476f / sigma;
    unsigned int state = optixGetPayload_1() ^ ((first + e.fgc_primitive_offset) * 0x85EBCA6Bu)
                         ^ 0xD1B54A35u;
    for (int part = 0; part < 2 && start < stop; ++part) {
        float end = part == 0 ? split : stop;
        float bound = 0.f;
        #pragma unroll
        for (unsigned int k = 0; k < max_y_count; ++k) {
            if (!(weight[k] > 0.f))
                continue;
            float lo = fmaf(alpha[k], start, beta[k]);
            float hi = alpha[k] == 0.f ? beta[k] : fmaf(alpha[k], end, beta[k]);
            float z = (lo <= 0.f && hi >= 0.f) || (hi <= 0.f && lo >= 0.f)
                      ? 0.f : fminf(fabsf(lo), fabsf(hi));
            bound += weight[k] * expf(-0.5f * z * z);
        }

        // reject exhausted proposals before evaluating the inverse cdf.
        bound *= 1.00001f;
        float mass = xz_mass * bound;
        float coord = erff((start - mode) * inv_width);
        float end_coord = erff((end - mode) * inv_width);
        while (mass > 0.f && coord < end_coord) {
            float u = pcg_uniform(state += 0x9E3779B9u);
            float chi = -logf(fmaxf(1.f - u, 1e-38f));
            coord = fmaxf(fmaf(2.f / mass, chi, coord), nextafterf(coord, CUDART_INF_F));
            if (!(coord < end_coord))
                break;
            float t = fmaxf(start, fmaf(erfinvf(coord), 1.f / inv_width, mode));
            if (!(t < end))
                break;

            // use one threshold for thinning and choosing the contributing child.
            float threshold = bound * pcg_uniform(state += 0x9E3779B9u);
            #pragma unroll
            for (unsigned int k = 0; k < max_y_count; ++k) {
                if (!(weight[k] > 0.f))
                    continue;
                float z = fmaf(alpha[k], t, beta[k]);
                threshold -= weight[k] * expf(-0.5f * z * z);
                if (threshold < 0.f) {
                    optixSetPayload_2(__float_as_uint(t));
                    optixSetPayload_3(sbt_data->shape_registry_id);
                    optixSetPayload_4(first + k);
                    return true;
                }
            }
        }
        start = end;
    }
    return true;
}

// cache axial ray coordinates for the small fixed-width fgc layouts.
template <unsigned int max_y_count>
DEVICE void sample_fgc_group(const OptixHitGroupData *sbt_data, const OptixEllipsoidsData &e,
                             unsigned int proxy_index, const Ray3f &ray) {
    // map the bvh proxy to its first xz factor and shared logical group.
    unsigned int first = proxy_index * e.primitives_per_column;
    bool single_xz = e.primitives_per_column == e.fgc_y_count;
    unsigned int xz_count = single_xz ? 1 : e.fgc_xz_count;
    unsigned int group_index = single_xz ? proxy_index / e.fgc_xz_count : proxy_index;
    const float *xz = e.fgc_xz + size_t(proxy_index) * xz_count * 5;
    const float *y = e.fgc_y + size_t(group_index) * e.fgc_y_count * 3;
    Vector3f axial[max_y_count];

    #pragma unroll
    for (unsigned int k = 0; k < max_y_count; ++k) {
        if (k >= e.fgc_y_count)
            break;
        float scale = y[3 * k + 1];
        axial[k] = Vector3f((ray.o.y() - y[3 * k]) / scale, ray.d.y() / scale, scale);
    }

    // project xz once per factor, reusing the existing expanded quaternion to match the rotation.
    for (unsigned int j = 0; j < xz_count; ++j, xz += 5) {
        unsigned int xz_first = first + j * e.fgc_y_count;
        Matrix3f rotation = e.rotation(xz_first);
        Vector3f scale(xz[2], 1.f, xz[3]);
        Vector3f origin = rotation.transposed_prod(Vector3f(ray.o.x() - xz[0], 0.f, ray.o.z() - xz[1])) / scale;
        Vector3f direction = rotation.transposed_prod(Vector3f(ray.d.x(), 0.f, ray.d.z())) / scale;

        // combine coordinates in expanded primitive order for support and inverse cdf sampling.
        #pragma unroll
        for (unsigned int k = 0; k < max_y_count; ++k) {
            if (k >= e.fgc_y_count)
                break;
            unsigned int child_index = xz_first + k;
            origin.y() = axial[k].x();
            direction.y() = axial[k].y();
            sample_fgc_projected_child(sbt_data, e, child_index, ray, origin, direction,
                                       Vector3f(scale.x(), axial[k].z(), scale.z()));
        }
    }
}

// clip the sampler to the finite group box while retaining the original ray parameter.
DEVICE bool clip_fgc_grid(const float *grid, const Ray3f &ray, float &t, float &stop) {
    for (unsigned int axis = 0; axis < 3; ++axis) {
        float o = ray.o[axis], d = ray.d[axis];
        if (d == 0.f) {
            if (o < grid[axis] || o > grid[3 + axis])
                return false;
            continue;
        }
        float a = (grid[axis] - o) / d, b = (grid[3 + axis] - o) / d;
        t = fmaxf(t, fminf(a, b));
        stop = fminf(stop, fmaxf(a, b));
    }
    return t < stop;
}

// test one density threshold and select the child that contributed the accepted event.
DEVICE bool fgc_grid_accept(const OptixEllipsoidsData &e, unsigned int group, unsigned int mask,
                            const Vector3f &point, float threshold, unsigned int &child_index) {
    const float *y = e.fgc_y + size_t(group) * e.fgc_y_count * 3;
    const float *xz = e.fgc_xz + size_t(group) * e.fgc_xz_count * 5;
    float q_y[8], y_density[8];
    for (unsigned int k = 0; k < e.fgc_y_count; ++k) {
        float dy = (point.y() - y[3 * k]) / y[3 * k + 1];
        q_y[k] = dy * dy;
        y_density[k] = expf(-0.5f * q_y[k]) / y[3 * k + 1];
    }

    // evaluate only the xz factors listed in the conservative cell mask.
    constexpr float inv_two_pi_3_2 = 0.063493635934241f;
    while (mask) {
        unsigned int j = __ffs(mask) - 1;
        mask &= mask - 1;
        const float *factor = xz + j * 5;
        unsigned int first = group * e.primitives_per_column + j * e.fgc_y_count;
        Vector3f local = e.rotation(first).transposed_prod(Vector3f(point.x() - factor[0], 0.f, point.z() - factor[1]));
        float dx = local.x() / factor[2], dz = local.z() / factor[3];
        float q_xz = dx * dx + dz * dz;
        float density_xz = inv_two_pi_3_2 * expf(-0.5f * q_xz) / (factor[2] * factor[3]);

        // keep the exact finite ellipsoid support for each contributing child.
        for (unsigned int k = 0; k < e.fgc_y_count; ++k) {
            unsigned int child = first + k;
            float extent = e.extents[child];
            if (q_xz + q_y[k] > extent * extent)
                continue;
            threshold -= e.opacities[child] * density_xz * y_density[k];
            if (threshold < 0.f) {
                child_index = child;
                return true;
            }
        }
    }
    return false;
}

// traverse the 4x4 xz grid and sample each cell's constant majorant.
DEVICE void sample_fgc_grid(const OptixHitGroupData *sbt_data, const OptixEllipsoidsData &e,
                            unsigned int group, const Ray3f &ray) {
    const float *grid = e.fgc_grid + size_t(group) * 54;
    float t = fmaxf(__uint_as_float(optixGetPayload_5()), 0.f);
    float stop = fminf(ray.maxt, __uint_as_float(optixGetPayload_2()));
    if (!clip_fgc_grid(grid, ray, t, stop))
        return;

    // initialize the cell indices and next crossing in the original ray parameter.
    float x_spacing = (grid[3] - grid[0]) * 0.25f, z_spacing = (grid[5] - grid[2]) * 0.25f;
    float x = (fmaf(ray.d.x(), t, ray.o.x()) - grid[0]) / x_spacing;
    float z = (fmaf(ray.d.z(), t, ray.o.z()) - grid[2]) / z_spacing;
    int ix = max(0, min(3, int(floorf(x)))), iz = max(0, min(3, int(floorf(z))));
    int sx = ray.d.x() > 0.f ? 1 : -1, sz = ray.d.z() > 0.f ? 1 : -1;
    float dx = ray.d.x() == 0.f ? CUDART_INF_F : x_spacing / fabsf(ray.d.x());
    float dz = ray.d.z() == 0.f ? CUDART_INF_F : z_spacing / fabsf(ray.d.z());
    float tx = isfinite(dx) ? t + dx * fmaxf(sx > 0 ? ix + 1 - x : x - ix, 0.f) : dx;
    float tz = isfinite(dz) ? t + dz * fmaxf(sz > 0 ? iz + 1 - z : z - iz, 0.f) : dz;

    // use an independent random sequence for each logical group on the ray.
    unsigned int state = optixGetPayload_1() ^ (group * 0x9E3779B9u) ^ (sbt_data->shape_registry_id * 0x85EBCA6Bu);
    while (ix >= 0 && ix < 4 && iz >= 0 && iz < 4 && t < stop) {
        const float *cell = grid + 6 + (4 * iz + ix) * 3;
        float end = fminf(stop, fminf(tx, tz)), majorant = cell[0];
        unsigned int mask = unsigned(cell[1]) | (unsigned(cell[2]) << 16);
        while (majorant > 0.f && t < end) {
            float u = pcg_uniform(state += 0x9E3779B9u);
            t = fmaxf(t - logf(fmaxf(1.f - u, 1e-38f)) / majorant, nextafterf(t, CUDART_INF_F));
            if (t >= end)
                break;

            // sample a real child in proportion to its density at the candidate point.
            unsigned int child;
            float threshold = majorant * pcg_uniform(state += 0x9E3779B9u);
            if (fgc_grid_accept(e, group, mask, ray.o + ray.d * t, threshold, child)) {
                optixSetPayload_2(__float_as_uint(t));
                optixSetPayload_3(sbt_data->shape_registry_id);
                optixSetPayload_4(child);
                return;
            }
        }

        // advance across both boundaries on a corner crossing.
        if (end == stop)
            return;
        bool step_x = tx <= tz, step_z = tz <= tx;
        if (step_x) { ix += sx; tx += dx; }
        if (step_z) { iz += sz; tz += dz; }
        t = end;
    }
}

// use the factored projection when support and sampling use the same ray frame.
DEVICE bool try_sample_fgc_group(const OptixHitGroupData *sbt_data, const OptixEllipsoidsData &e,
                                 unsigned int proxy_index, const Ray3f &ray) {
    if (!e.fgc_y_count || e.fgc_y_count > 8)
        return false;
    if (ray.o != make_vector3f(optixGetWorldRayOrigin()) || ray.d != make_vector3f(optixGetWorldRayDirection()))
        return false;

    // use the grid only for its explicitly selected finite-support sampling mode.
    if (e.fgc_grid) {
        sample_fgc_grid(sbt_data, e, proxy_index, ray);
        return true;
    }

    // limit the fully unrolled axial cache for common group widths.
    if (e.fgc_y_count <= 4)
        sample_fgc_group<4>(sbt_data, e, proxy_index, ray);
    else
        sample_fgc_group<8>(sbt_data, e, proxy_index, ray);
    return true;
}

/**
 * Any-hit handler for the CollectEllipsoids coverage queries
 * (Scene::ray_collect_ellipsoids): append the primitives whose extent
 * shell contains the ray ORIGIN to a caller-provided per-ray device
 * buffer. Containing primitives are visible to the traversal through
 * their forward exit hit (interior reporting in __intersection__ellipsoids
 * for analytic shells, un-culled back faces for mesh shells: both fire
 * exactly once per primitive on convex shells); non-containing primitives
 * ahead of the origin also fire but fail the containment test. Payloads:
 *
 *   payload 0 (in)     Mitsuba ray flags
 *   payload 1 (in/out) number of primitives written
 *   payload 2 (in)     low 32 bits of this ray's buffer slot address
 *   payload 3 (in)     high 32 bits of this ray's buffer slot address
 *   payload 4 (in)     slot capacity (pairs); extras are dropped like a
 *                      full coverage stack in the walk-based integrator
 *
 * Each entry is an (shape_registry_id, prim_index) pair of unsigned ints.
 */
DEVICE void append_covering_ellipsoid(const OptixHitGroupData *sbt_data, unsigned int prim_index,
                                      bool deduplicate = false) {
    unsigned int count = optixGetPayload_1();
    if (count >= optixGetPayload_4())
        return;
    unsigned long long ptr = ((unsigned long long) optixGetPayload_3() << 32) | optixGetPayload_2();
    unsigned int *out = (unsigned int *) ptr;

    // suppress duplicate reports from the two triangles of a shared footprint.
    if (deduplicate)
        for (unsigned int i = 0; i < count; ++i)
            if (out[2 * i] == sbt_data->shape_registry_id && out[2 * i + 1] == prim_index)
                return;
    out[2 * count] = sbt_data->shape_registry_id;
    out[2 * count + 1] = prim_index;
    optixSetPayload_1(count + 1);
}

DEVICE void collect_fgc_factor_plane(const OptixHitGroupData *sbt_data, const OptixEllipsoidsData &e,
                                     unsigned int triangle) {
    // project the point once per xz factor and recover its original height.
    unsigned int first = (triangle / 2) * e.fgc_y_count;
    float3 ro = optixGetWorldRayOrigin();
    float y = __uint_as_float(optixGetPayload_5());
    Vector3f center = e.center(first), scale = e.scale(first);
    Vector3f local = e.rotation(first).transposed_prod(Vector3f(ro.x - center.x(), 0.f, ro.z - center.z()));

    // test each child's finite ellipsoid and return its expanded primitive id.
    for (unsigned int k = 0; k < e.fgc_y_count; ++k) {
        unsigned int child = first + k;
        float ext = e.extents[child];
        Vector3f q(local.x() / (scale.x() * ext), (y - e.center(child).y()) / (e.scale(child).y() * ext),
                   local.z() / (scale.z() * ext));
        if (squared_norm(q) <= 1.f)
            append_covering_ellipsoid(sbt_data, child, true);
    }
}

DEVICE void collect_anyhit_ellipsoids(const OptixHitGroupData *sbt_data,
                                      unsigned int prim_index) {
    const OptixEllipsoidsData &e = *((const OptixEllipsoidsData *) sbt_data->data);
    if (e.subprimitive_count > 1)
        prim_index /= e.subprimitive_count;

    Vector3f center   = e.center(prim_index);
    Vector3f scale    = e.scale(prim_index);
    Matrix3f rotation = e.rotation(prim_index);
    float ext = e.extents[prim_index];

    float3 ro = optixGetWorldRayOrigin();
    Vector3f x(ro.x, ro.y, ro.z);
    Vector3f q = rotation.transposed_prod(x - center) / (scale * ext);
    float r2 = squared_norm(q);

    if (r2 <= 1.f)
        append_covering_ellipsoid(sbt_data, prim_index);
}
#endif
