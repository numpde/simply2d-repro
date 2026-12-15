Predict NMR chemical shifts in ppm for ¹H, ¹³C, ¹⁹F, ³¹P, ¹¹B and ²⁹Si. Give the structure as SMILES and choose the nuclei. A language model reads plain English. Use JSON to specify the exact list of molecules and conditions yourself.

Plain English
Predict ¹H and ¹³C shifts for ethanol (CCO) in CDCl3. Use maximum detail and five significant digits.

JSON
{"entries":[{"smiles":"CCO","nuclei":["1H","13C"],"solvent":"CDCl3"}],"output":{"verbosity":"max","shift_significant_digits":5}}

List each molecule and solvent combination separately. Results follow the interpreted order, including repeats. Each shift identifies an atom or group. For ¹H you get one average for the hydrogens attached to each atom.

Choose 1 to 10 significant digits (default 4). Use “low” for shifts, atom labels and model details. “medium” (default) adds the input SMILES. “max” adds software versions and device. Results use simply2d.prediction.v2.
