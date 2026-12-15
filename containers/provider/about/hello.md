Predict NMR chemical shifts in ppm for ¹H, ¹³C, ¹⁹F, ³¹P, ¹¹B and ²⁹Si. Give the structure as SMILES and choose the nuclei. Write in plain English or send JSON.

Plain English
Predict ¹H and ¹³C shifts for vanillin (COc1cc(C=O)ccc1O) in CDCl3. Use maximum detail and five significant digits.

JSON
{"entries":[{"smiles":"COc1cc(C=O)ccc1O","nuclei":["1H","13C"],"solvent":"CDCl3"}],"output":{"verbosity":"max","shift_significant_digits":5}}

A language model reads prose. For several samples, put each SMILES, its nuclei and its solvent on one line per sample. Use JSON to set the pairings directly. Results match each shift to an atom or group. For ¹H you get one average for the hydrogens attached to each atom.

Choose 1 to 10 significant digits (default 4). Use “low” for shifts, atom labels and model details. “medium” (default) adds the input SMILES. “max” adds software versions and device. Results use simply2d.prediction.v2.
