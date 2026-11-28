import pytest
import graphics.gem as mod

CASES = [
    ("gem_facet_normal_recompute", (1,)),
    ("gem_tir_escape_path", (1,)),
    ("gem_dispersion_spectral_branch", (1,)),
    ("gem_caustic_buffer_lifetime", (1,)),
    ("gem_envmap_mip_roughness", (1,)),
    ("gem_rotation_replay_deterministic", (1,)),
    ("load_gem", (1,)),
    ("build_facets", (1,)),
    ("shade_gem", (1,)),
    ("present_gem", (1,)),
    ("validate_gem", (1,)),
    ("metrics_gem", (1,)),
    ("audit_gem", (1,)),
    ("fallback_gem", (1,)),
    ("determinism_gem", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
