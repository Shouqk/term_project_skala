import time
import numpy as np
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from pyscf import gto, dft
from skala.pyscf import SkalaKS

def compute_energy_and_time(mol, xc_name, is_skala=False):
    """Runs SCF calculation and returns (Total Energy, Wall Time)."""
    start_time = time.time()
    
    if is_skala:
        mf = SkalaKS(mol, xc=xc_name)
    else:
        mf = dft.RKS(mol) if mol.spin == 0 else dft.UKS(mol)
        mf.xc = xc_name
        
    energy = mf.kernel()
    wall_time = time.time() - start_time
    
    # Check convergence
    if not mf.converged:
        print(f"Warning: {xc_name} did not converge!")
        
    return energy, wall_time

def run_benchmark():
    # 1. Define Benzene Geometry
    benzene_xyz = """
    C    0.0000000    1.3966600    0.0000000
    C    1.2095300    0.6983300    0.0000000
    C    1.2095300   -0.6983300    0.0000000
    C    0.0000000   -1.3966600    0.0000000
    C   -1.2095300   -0.6983300    0.0000000
    C   -1.2095300    0.6983300    0.0000000
    H    0.0000000    2.4839800    0.0000000
    H    2.1512200    1.2419900    0.0000000
    H    2.1512200   -1.2419900    0.0000000
    H    0.0000000   -2.4839800    0.0000000
    H   -2.1512200   -1.2419900    0.0000000
    H   -2.1512200    1.2419900    0.0000000
    """
    
    mol_benzene = gto.M(atom=benzene_xyz, basis="def2-tzvp", verbose=0)
    
    # Define isolated atoms (Spin polarized)
    # Carbon: 2 unpaired p-electrons (Spin = 2)
    mol_c = gto.M(atom="C 0 0 0", basis="def2-tzvp", spin=2, verbose=0)
    # Hydrogen: 1 unpaired s-electron (Spin = 1)
    mol_h = gto.M(atom="H 0 0 0", basis="def2-tzvp", spin=1, verbose=0)

    functionals = [
        {"name": "pbe", "is_skala": False, "type": "GGA"},
        {"name": "b3lyp", "is_skala": False, "type": "Hybrid"},
        {"name": "skala-1.1", "is_skala": True, "type": "Deep Learning"}
    ]

    print(f"{'Functional':<15} | {'Type':<15} | {'E_Benzene (Ha)':<15} | {'Atomization (kcal/mol)':<25} | {'SCF Runtime (s)'}")
    print("-" * 90)

    # Reference Experimental Electronic Atomization Energy (D_e) for Benzene is ~1372 kcal/mol
    
    for fx in functionals:
        name = fx["name"]
        is_skala = fx["is_skala"]
        
        # Compute molecular and atomic energies
        e_benz, t_benz = compute_energy_and_time(mol_benzene, name, is_skala)
        e_c, _ = compute_energy_and_time(mol_c, name, is_skala)
        e_h, _ = compute_energy_and_time(mol_h, name, is_skala)
        
        # Calculate Atomization Energy: D_e = sum(E_atoms) - E_molecule
        # 1 Hartree = 627.509 kcal/mol
        ae_hartree = (6 * e_c) + (6 * e_h) - e_benz
        ae_kcal = ae_hartree * 627.509
        
        print(f"{name:<15} | {fx['type']:<15} | {e_benz:<15.4f} | {ae_kcal:<25.2f} | {t_benz:.2f} s")

if __name__ == "__main__":
    run_benchmark()