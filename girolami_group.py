import csv
from collections import Counter
from rdkit import Chem
from rdkit.Chem import Descriptors, Draw

# Girolami atomic volume map
volume_map = {
    "H": 1,
    "Li": 2, "Be": 2, "B": 2, "C": 2, "N": 2, "O": 2, "F": 2,
    "Na": 4, "Mg": 4, "Al": 4, "Si": 4, "P": 4, "S": 4, "Cl": 4,
    "K": 5, "Ca": 5, "Ga": 5, "Ge": 5, "As": 5, "Se": 5, "Br": 5,
    "Rb": 7.5, "Sr": 7.5, "In": 7.5, "Sn": 7.5, "Sb": 7.5, "Te": 7.5, "I": 7.5,
    "Cs": 9, "Ba": 9, "Tl": 9, "Pb": 9, "Bi": 9
}

def predict_density(smiles):
    # Original mol without hydrogens for drawing
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles}")

    # Add hydrogens for calculation
    mol_H = Chem.AddHs(mol)

    # Count atoms
    atom_counts = Counter(atom.GetSymbol() for atom in mol_H.GetAtoms())

    # Calculate molar volume
    molar_volume = 0.0
    for atom, count in atom_counts.items():
        if atom not in volume_map:
            raise ValueError(f"Element '{atom}' not supported by Girolami method")
        molar_volume += volume_map[atom] * count

    # Molecular weight
    molecular_weight = Descriptors.MolWt(mol_H)

    # Density calculations
    density = molecular_weight / (3.85 * molar_volume)
    error_density = molecular_weight / (3.74 * molar_volume)

    return mol, density, error_density  # Return mol without Hs for drawing

if __name__ == "__main__":
    try:
        with open("molecules.csv", newline='') as csvfile:
            reader = csv.DictReader(csvfile)

            mols_for_drawing = []
            legends = []

            print(f"{'Compound':<40} {'Density (g/cm³)':>20} {'Error Density (g/cm³)':>25}")
            print("-" * 90)

            for row in reader:
                name = row["compound"]
                smiles = row["smiles"]

                try:
                    mol, density, error_density = predict_density(smiles)
                    print(f"{name:<40} {density:>20.3f} {error_density:>25.3f}")

                    mol_no_H = Chem.RemoveHs(mol)
                    legend = f"{name}\nDensity: {density:.3f} g/cm³\nError: {error_density:.3f} g/cm³"
                    mols_for_drawing.append(mol_no_H)
                    legends.append(legend)

                except Exception as e:
                    print(f"{name:<40} {'Error':>20} ({e})")

            # Save grid image
            if mols_for_drawing:
                img = Draw.MolsToGridImage(
                    mols_for_drawing,
                    molsPerRow=4,
                    subImgSize=(300, 300),
                    legends=legends
                )
                img.save("molecules_grid_girolami.png")
                print("\n2D structure grid saved as 'molecules_girolami.png'")

    except FileNotFoundError:
        print("Error: 'molecules.csv' file not found.")
    except Exception as e:
        print(f"Unexpected error: {e}")
