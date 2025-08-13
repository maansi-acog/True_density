import sys
from rdkit import Chem
from rdkit.Chem import Descriptors, Draw

def predict_density(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Invalid SMILES string")

    mol = Chem.AddHs(mol)
    total_volume = 0.0
    processed_atoms = set()

    # --- Step 1: Substructure handling ---
    # Benzene frame (carbons only): 75.2
    benzene = Chem.MolFromSmarts("c1ccccc1")
    for match in mol.GetSubstructMatches(benzene):
        total_volume += 75.2
        processed_atoms.update(match)

    # Naphthalene frame (carbons only): 123.7
    naphthalene = Chem.MolFromSmarts("c1ccc2ccccc2c1")
    for match in mol.GetSubstructMatches(naphthalene):
        total_volume += 123.7
        processed_atoms.update(match)

    # --- Step 2: Hydrogen bonding corrections ---
    # COOH → O–H···O = –2.6
    cooh = Chem.MolFromSmarts('[C](=O)[OH]')
    total_volume += len(mol.GetSubstructMatches(cooh)) * -2.6

    # CONH or CONH2 → N–H···O = –2.8
    conh = Chem.MolFromSmarts('[C](=O)[NH]')
    conh2 = Chem.MolFromSmarts('[C](=O)[NH2]')
    total_volume += (len(mol.GetSubstructMatches(conh)) + len(mol.GetSubstructMatches(conh2))) * -2.8

    # N–H···N → –0.3
    nh_n = Chem.MolFromSmarts('[NH][N]')
    total_volume += len(mol.GetSubstructMatches(nh_n)) * -0.3

    # Non-aromatic rings (5/6-membered) → –3.0
    ring_info = mol.GetRingInfo()
    for ring in ring_info.AtomRings():
        if len(ring) in [5, 6]:
            if not any(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
                if not any(i in processed_atoms for i in ring):
                    total_volume += -3.0
                    processed_atoms.update(ring)

    # --- Step 3: Process individual atoms not in substructures ---
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        if idx in processed_atoms:
            continue

        symbol = atom.GetSymbol()
        bonds = atom.GetBonds()
        bond_types = [b.GetBondType().name for b in bonds]

        # Hydrogen
        if symbol == 'H':
            total_volume += 6.9

        # Carbon bonding patterns
        elif symbol == 'C':
            s = bond_types.count('SINGLE')
            d = bond_types.count('DOUBLE')
            t = bond_types.count('TRIPLE')

            if d == 2:
                total_volume += 15.3  # 2 double bonds
            elif d == 1 and s == 2:
                total_volume += 13.7  # 1 double, 2 single
            elif t == 1 and s == 1:
                total_volume += 15.3  # 1 triple, 1 single
            elif s == 4:
                total_volume += 11.0  # 4 single bonds
            else:
                total_volume += 15.3  # default

        # Oxygen bonding
        elif symbol == 'O':
            if 'DOUBLE' in bond_types:
                total_volume += 14.0
            else:
                total_volume += 9.2

        # Nitrogen bonding
        elif symbol == 'N':
            if 'TRIPLE' in bond_types or len(bonds) == 1:
                total_volume += 16.0
            elif 'DOUBLE' in bond_types or atom.GetIsAromatic():
                total_volume += 12.8
            else:
                total_volume += 7.2

        elif symbol == 'S':
            total_volume += 23.8
        elif symbol == 'F':
            total_volume += 12.8
        elif symbol == 'Cl':
            total_volume += 26.7
        elif symbol == 'Br':
            total_volume += 33.0
        elif symbol == 'I':
            total_volume += 45.0
        else:
            raise ValueError(f"Unsupported element: {symbol}")

    # --- Step 4: Final density computation ---
    mol_weight = Descriptors.MolWt(mol)
    density = (mol_weight * 1.660) / total_volume
    error_density = (mol_weight * 1.645) / total_volume
    return mol, density, error_density

# --- Step 5: Main execution block ---
if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python immirzi.py 'SMILES_STRING'")
        sys.exit(1)

    smiles = sys.argv[1]
    try:
        mol, density, error_density = predict_density(smiles)
        print(f"Predicted density: {density:.3f} g/cm³")
        print(f"Error density: {error_density:.3f} g/cm³")

        # Remove hydrogens for drawing
        mol_no_H = Chem.RemoveHs(mol)
        legend = f"Density: {density:.3f} g/cm³\nError density: {error_density:.3f} g/cm³"
        img = Draw.MolsToGridImage(
            [mol_no_H],
            molsPerRow=1,
            subImgSize=(400, 400),
            legends=[legend]
        )
        img.save("single_molecule_immirzi.png")
        print("2D structure saved as 'single_molecule_immirzi.png'")
    except Exception as e:
        print(f"Error: {e}")
