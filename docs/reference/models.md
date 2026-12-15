# Models

Canonical validation and benchmark cases used by the tutorials and the test suite. Each model lives in its own
submodule and exposes a `generate_*` factory returning a ready-to-solve case, for example:

```python
from flapjax.models.goland_wing.goland_wing import generate_goland_wing
from flapjax.models.pazy.swept.swept_pazy_wing import generate_swept_pazy_wing
from flapjax.models.simple_hale.simple_hale import generate_simple_hale
```

| Model                          | Module                                             |
|--------------------------------|----------------------------------------------------|
| Geradin cantilever beam        | `flapjax.models.geradin_beam.geradin_beam`         |
| Flying spaghetti               | `flapjax.models.flying_spaghetti.flying_spaghetti` |
| Flexible double pendulum       | `flapjax.models.double_pendulum.double_pendulum`   |
| Generic cantilever wing        | `flapjax.models.cantilever_wing.cantilever_wing`   |
| Goland wing                    | `flapjax.models.goland_wing.goland_wing`           |
| Patil wing                     | `flapjax.models.patil_wing.patil_wing`             |
| Pazy wing (straight)           | `flapjax.models.pazy.straight.pazy_wing`           |
| Pazy wing (swept, 10° and 20°) | `flapjax.models.pazy.swept.swept_pazy_wing`        |
| Simple HALE                    | `flapjax.models.simple_hale.simple_hale`           |
| X-HALE                         | `flapjax.models.xhale.xhale`                       |

::: flapjax.models
