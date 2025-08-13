from rdkit import Chem
from rdkit.Chem import Descriptors, Draw
from collections import Counter
import sys

# Girolami atomic volume mapping
volume_map = {
    "H": 1,
    "Li": 2, "Be": 2, "B": 2, "C": 2, "N": 2, "O": 2, "F": 2,
    "Na": 4, "Mg": 4, "Al": 4, "Si": 4, "P": 4, "S": 4, "Cl": 4,
    "K": 5, "Ca": 5, "Ga": 5, "Ge": 5, "As": 5, "Se": 5, "Br": 5,
    "Rb": 7.5, "Sr": 7.5, "In": 7.5, "Sn": 7.5, "Sb": 7.5, "Te": 7.5, "I": 7.5,
    "Cs": 9, "Ba": 9, "Tl": 9, "Pb": 9, "Bi": 9
}

def predict_density(smiles):
    # Mol without Hs for drawing
    mol_no_H = Chem.MolFromSmiles(smiles)
    if mol_no_H is None:
        raise ValueError(f"Invalid SMILES string: {smiles}")

    # Add hydrogens for calculation
    mol_H = Chem.AddHs(mol_no_H)

    # Count atoms
    atom_counts = Counter(atom.GetSymbol() for atom in mol_H.GetAtoms())

    molar_volume = 0.0
    for atom, count in atom_counts.items():
        if atom not in volume_map:
            raise ValueError(f"Element '{atom}' not supported by Girolami method")
        molar_volume += volume_map[atom] * count

    molecular_weight = Descriptors.MolWt(mol_H)

    density = molecular_weight / (3.85 * molar_volume)
    error_density = molecular_weight / (3.74 * molar_volume)

    return mol_no_H, density, error_density

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python girolami.py 'SMILES_STRING'")
        sys.exit(1)

    smiles = sys.argv[1]
    try:
        mol, density, error_density = predict_density(smiles)

        print(f"Predicted density: {density:.3f} g/cm³")
        print(f"Error density: {error_density:.3f} g/cm³")

        legend = f"Density: {density:.3f} g/cm³\nError density: {error_density:.3f} g/cm³"
        img = Draw.MolsToGridImage(
            [mol],
            molsPerRow=1,
            subImgSize=(400, 400),
            legends=[legend]
        )
        img.save("single_molecule_girolami.png")
        print("2D structure saved as 'single_molecule_girolami.png'")

    except Exception as e:
        print(f"Error: {e}")
