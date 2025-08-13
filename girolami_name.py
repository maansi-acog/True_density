import requests
from rdkit import Chem
from rdkit.Chem import Descriptors
from collections import Counter
import sys

# --- Girolami atomic volume map ---
volume_map = {
    "H": 1,
    "Li": 2, "Be": 2, "B": 2, "C": 2, "N": 2, "O": 2, "F": 2,
    "Na": 4, "Mg": 4, "Al": 4, "Si": 4, "P": 4, "S": 4, "Cl": 4,
    "K": 5, "Ca": 5, "Ga": 5, "Ge": 5, "As": 5, "Se": 5, "Br": 5,
    "Rb": 7.5, "Sr": 7.5, "In": 7.5, "Sn": 7.5, "Sb": 7.5, "Te": 7.5, "I": 7.5,
    "Cs": 9, "Ba": 9, "Tl": 9, "Pb": 9, "Bi": 9
}

# --- Name to SMILES using NIH CACTUS Resolver ---
def name_to_smiles(name):
    url = f"https://cactus.nci.nih.gov/chemical/structure/{name}/smiles"
    response = requests.get(url)
    if response.status_code == 200:
        return response.text.strip()
    else:
        raise ValueError(f" No SMILES found for: {name}")

# --- Girolami density predictor ---
def predict_density(smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    if mol is None:
        raise ValueError("Invalid SMILES string")

    atom_counts = Counter(atom.GetSymbol() for atom in mol.GetAtoms())

    molar_volume = 0.0
    for atom, count in atom_counts.items():
        if atom not in volume_map:
            raise ValueError(f"Element '{atom}' not supported by Girolami method")
        molar_volume += volume_map[atom] * count

    molecular_weight = Descriptors.MolWt(mol)
    density = molecular_weight / (3.85 * molar_volume)
    return density

# --- Main execution ---
if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python girolami_from_name.py 'compound_name'")
        sys.exit(1)

    compound_name = sys.argv[1]
    try:
        smiles = name_to_smiles(compound_name)
        density = predict_density(smiles)
        print(f"\nCompound: {compound_name}")
        print(f"SMILES: {smiles}")
        print(f"Predicted Density: {density:.3f} g/cm³")
    except Exception as e:
        print(f"Error: {e}")
