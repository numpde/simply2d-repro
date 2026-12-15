Predict NMR chemical shifts in ppm for ¹H, ¹³C, ¹⁹F, ³¹P, ¹¹B and ²⁹Si. Give the structure as SMILES and choose the nuclei. A language model reads requests written in plain English. You can also send JSON to skip that step.

Plain English
Predict ¹H and ¹³C shifts for ethanol (CCO) in CDCl3.

JSON
{"entries":[{"smiles":"CCO","nuclei":["1H","13C"],"solvent":"CDCl3"}]}

For several molecules or solvents, list each combination separately. Results follow your order, including repeats. Each shift points to the atom or group it describes. For ¹H you get one average for the hydrogens attached to each atom.

The default is four significant digits and medium detail. “low” gives shifts and atom labels. “medium” adds input SMILES. “max” adds software versions and device. Ask in words or add "output":{"verbosity":"max","shift_significant_digits":5} alongside "entries". Choose 1 to 10 significant digits. Results use simply2d.prediction.v2.
