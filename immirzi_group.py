import csv
from rdkit import Chem
from rdkit.Chem import Descriptors, Draw

def predict_density(smiles):
    # Original molecule for drawing (no Hs)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Invalid SMILES string")

    # Add hydrogens for calculation only
    mol_H = Chem.AddHs(mol)
    total_volume = 0.0
    processed_atoms = set()

    # Benzene
    benzene = Chem.MolFromSmarts("c1ccccc1")
    for match in mol_H.GetSubstructMatches(benzene):
        total_volume += 75.2
        processed_atoms.update(match)

    # Naphthalene
    naphthalene = Chem.MolFromSmarts("c1ccc2ccccc2c1")
    for match in mol_H.GetSubstructMatches(naphthalene):
        total_volume += 123.7
        processed_atoms.update(match)

    # Hydrogen bonding corrections
    cooh = Chem.MolFromSmarts('[C](=O)[OH]')
    total_volume += len(mol_H.GetSubstructMatches(cooh)) * -2.6

    conh = Chem.MolFromSmarts('[C](=O)[NH]')
    conh2 = Chem.MolFromSmarts('[C](=O)[NH2]')
    total_volume += (len(mol_H.GetSubstructMatches(conh)) + len(mol_H.GetSubstructMatches(conh2))) * -2.8

    nh_n = Chem.MolFromSmarts('[NH][N]')
    total_volume += len(mol_H.GetSubstructMatches(nh_n)) * -0.3

    # Non-aromatic 5/6-membered rings
    ring_info = mol_H.GetRingInfo()
    for ring in ring_info.AtomRings():
        if len(ring) in [5, 6]:
            if not any(mol_H.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
                if not any(i in processed_atoms for i in ring):
                    total_volume += -3.0
                    processed_atoms.update(ring)

    # Individual atoms
    for atom in mol_H.GetAtoms():
        idx = atom.GetIdx()
        if idx in processed_atoms:
            continue

        symbol = atom.GetSymbol()
        bonds = atom.GetBonds()
        bond_types = [b.GetBondType().name for b in bonds]

        if symbol == 'H':
            total_volume += 6.9
        elif symbol == 'C':
            s = bond_types.count('SINGLE')
            d = bond_types.count('DOUBLE')
            t = bond_types.count('TRIPLE')
            if d == 2:
                total_volume += 15.3
            elif d == 1 and s == 2:
                total_volume += 13.7
            elif t == 1 and s == 1:
                total_volume += 15.3
            elif s == 4:
                total_volume += 11.0
            else:
                total_volume += 15.3
        elif symbol == 'O':
            if 'DOUBLE' in bond_types:
                total_volume += 14.0
            else:
                total_volume += 9.2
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

    mol_weight = Descriptors.MolWt(mol_H)
    density = (mol_weight * 1.660) / total_volume
    error_density = (mol_weight * 1.645) / total_volume

    return mol, density, error_density  # mol without Hs for drawing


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

            if mols_for_drawing:
                img = Draw.MolsToGridImage(
                    mols_for_drawing,
                    molsPerRow=4,
                    subImgSize=(300, 300),
                    legends=legends
                )
                img.save("molecules_immirzi.png")
                print("\n2D structure grid saved as 'molecules_immirzi.png'")

    except FileNotFoundError:
        print("Error: 'molecules.csv' file not found.")
    except Exception as e:
        print(f"Unexpected error: {e}")
