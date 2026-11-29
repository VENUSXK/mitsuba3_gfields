#include <math_constants.h>

#include <mitsuba/render/optix/matrix.cuh>
#include <mitsuba/render/optix/common.h>

// Include all shapes CUDA headers to generate their PTX programs
#include <mitsuba/render/optix/shapes.h>

enum class ShapeType : uint32_t {
    Mesh            = 1u << 0,
    Rectangle       = Mesh | (1u << 1),
    BSplineCurve    = 1u << 2,
    LinearCurve     = 1u << 3,
    Cylinder        = 1u << 4,
    Disk            = 1u << 5,
    SDFGrid         = 1u << 6,
    Sphere          = 1u << 7,
    Ellipsoids      = 1u << 8,
    EllipsoidsMesh  = Mesh | (1u << 9),
    Instance        = 1u << 10,
    ShapeGroup      = 1u << 11,
    // IMPORTANT: Keep in sync with shape.h!
};

/**
 * Any-hit program for the volumetric-primitive queries issued by
 * \c Scene::ray_transmittance_ellipsoids, \c Scene::ray_sample_ellipsoids
 * and \c Scene::ray_collect_ellipsoids (see interaction.h RayFlags and
 * shapes/optix/ellipsoids.cuh for the per-mode payload layouts; payload 0
 * always carries the Mitsuba ray-flag bits selecting the mode).
 *
 * Ellipsoid primitives dispatch to the shared handlers. Hits on any other
 * shape are accepted as-is so ordinary geometry blocks/clips the query --
 * except in collect mode, where surfaces are irrelevant to point coverage
 * and committing one would prune containing shells behind it.
 * Regular ray_intersect / ray_test traces disable any-hit execution
 * entirely (OPTIX_RAY_FLAG_DISABLE_ANYHIT + invoke=false), so this program
 * only runs for the dedicated queries.
 */
extern "C" __global__ void __anyhit__transmittance() {
    const OptixHitGroupData *sbt_data =
        (OptixHitGroupData *) optixGetSbtDataPointer();
    unsigned int shape_type = sbt_data->shape_type;
    unsigned int prim_index = optixGetPrimitiveIndex();
    unsigned int mi_ray_flags = optixGetPayload_0();
    bool shadow = (mi_ray_flags & (MiTransmittanceEllipsoids | MiStochasticEllipsoids)) != 0;

    bool is_ellipsoids =
        shape_type == (unsigned int) ShapeType::EllipsoidsMesh ||
        shape_type == (unsigned int) ShapeType::Ellipsoids;

    if (is_ellipsoids) {
        const OptixEllipsoidsData &e = *((const OptixEllipsoidsData *) sbt_data->data);
        // collect lut box ids with the existing bounded per-ray buffer.
        if (e.fgc_lut_bounds) {
            if (mi_ray_flags & MiCollectEllipsoids)
                append_covering_ellipsoid(sbt_data, prim_index);
            optixIgnoreIntersection();
            return;
        }
        // use planes for coverage and box exits for free-flight and shadow rays.
        if (shape_type == (unsigned int) ShapeType::EllipsoidsMesh && e.fgc_y_count) {
            if (e.subprimitive_count == 2) {
                if (mi_ray_flags & MiCollectEllipsoids)
                    collect_fgc_factor_plane(sbt_data, e, prim_index);
            } else if (optixIsBackFaceHit()) {
                Ray3f ray = get_ray();
                if (mi_ray_flags & MiSampleEllipsoids) {
                    ray.maxt = __uint_as_float(optixGetPayload_6());
                    if (e.fgc_mixture_sampling)
                        sample_fgc_factor_mixture(sbt_data, e, prim_index, ray);
                    else {
                        bool tracked = e.fgc_delta_tracking && (e.fgc_y_count <= 4
                            ? sample_fgc_factor_delta_tracking<4>(sbt_data, e, prim_index, ray)
                            : sample_fgc_factor_delta_tracking<8>(sbt_data, e, prim_index, ray));
                        if (!tracked)
                            sample_fgc_factor_mesh(sbt_data, e, prim_index, ray);
                    }
                } else if (shadow) {
                    ray.maxt = __uint_as_float(optixGetPayload_3());
                    if (transmittance_fgc_factor_mesh(e, prim_index, mi_ray_flags, ray))
                        return;
                }
            }
            optixIgnoreIntersection();
            return;
        }
        // preserve front-face shadow semantics for regular meshes and ignore hits past the emitter.
        if (shadow && (optixGetRayTmax() > __uint_as_float(optixGetPayload_3()) ||
                       (shape_type == (unsigned int) ShapeType::EllipsoidsMesh && optixIsBackFaceHit()))) {
            optixIgnoreIntersection();
            return;
        }
        bool grouped = shape_type == (unsigned int) ShapeType::Ellipsoids && e.primitives_per_column > 1;
        unsigned int count = grouped ? e.primitives_per_column : 1;
        unsigned int first = grouped ? prim_index * count : prim_index;
        Ray3f ray = get_ray();
        if (grouped)
            ray.maxt = __uint_as_float(optixGetAttribute_1());

        // reuse the group factors for gaussian free-flight sampling.
        if (grouped && (mi_ray_flags & MiSampleEllipsoids) && try_sample_fgc_group(sbt_data, e, prim_index, ray)) {
            optixIgnoreIntersection();
            return;
        }

        // test child supports and reuse the existing per-gaussian contributions.
        for (unsigned int k = 0; k < count; ++k) {
            unsigned int child_index = first + k;
            float t;
            unsigned int hit_kind;
            bool interior = (optixGetRayFlags() & OPTIX_RAY_FLAG_ENFORCE_ANYHIT) != 0;
            if (grouped && !ellipsoid_support_hit(e, child_index, ray, interior, t, hit_kind))
                continue;

            // accumulate every child before ignoring the single column event.
            bool backfacing = grouped ? hit_kind == OPTIX_HIT_KIND_TRIANGLE_BACK_FACE : optixIsBackFaceHit();
            if (mi_ray_flags & MiSampleEllipsoids)
                sample_anyhit_ellipsoids(sbt_data, child_index, backfacing);
            else if (mi_ray_flags & MiCollectEllipsoids)
                collect_anyhit_ellipsoids(sbt_data, child_index);
            else if (transmittance_anyhit_ellipsoids(sbt_data->data, child_index, mi_ray_flags))
                return;
        }
        optixIgnoreIntersection();
    } else if ((mi_ray_flags & MiCollectEllipsoids) ||
               (shadow && optixGetRayTmax() > __uint_as_float(optixGetPayload_3()))) {
        optixIgnoreIntersection();
    }
    // else: accept the hit (opaque blocker; in sample mode the committed
    // closest surface clips the query and is returned as the preliminary
    // intersection)
}
