# Simply2D NMR provider

This NMR Hub provider uses [Simply2D](https://github.com/KratenaLab/simply2d)
to predict ¹H, ¹³C, ¹⁹F, ³¹P, ¹¹B and ²⁹Si chemical shifts from SMILES.

## Attribution and licences

**Nicolas Kratena, Pia B. Gartlgruber, David Fröschl and Peter Gärtner**
(TU Wien) developed Simply2D. Please cite their
[paper](https://doi.org/10.26434/chemrxiv.15013622/v1) and
[data and model release](https://doi.org/10.48436/3grjr-bv496).

The upstream code uses the [MIT licence](https://github.com/KratenaLab/simply2d/blob/f9f4a6042d333ae41dbfbc167164d0c98185003f/LICENSE).
The released data and model weights use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
See the [source dataset credits](https://github.com/KratenaLab/simply2d/blob/f9f4a6042d333ae41dbfbc167164d0c98185003f/README.md#licence)
for NMRexp and Ilm-NMR-P31.

## Predicting ¹³C shifts for ethanol in two solvents

### Job input

Submit this sentence as the `peaks_from_mol` job specification.

> Predict ¹³C shifts for CCO in DMSO-d6 and again in CDCl3.

### Published result

The report lists DMSO-d6 first and CDCl3 second. For each solvent, it gives
two predicted shifts in ppm, one for ethanol’s CH₃ carbon and one for its
CH₂ carbon.

### How the provider interpreted the request

The API exposes the original sentence and the report. The JSON below
reconstructs the provider’s internal input from that report.

```json
{
  "entries": [
    {"smiles": "CCO", "nuclei": ["13C"], "solvent": "DMSO-d6", "entry_id": null},
    {"smiles": "CCO", "nuclei": ["13C"], "solvent": "CDCl3", "entry_id": null}
  ],
  "output": {"verbosity": "medium", "shift_significant_digits": 4}
}
```

## Localhost deployment

Run `make help` for setup, build and deployment commands. Configure the
API credentials and chat endpoint for the [localhost deployment](deployments/localhost/).
See the [test guide](tests/README.md) for examples and checks.
