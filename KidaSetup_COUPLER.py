"""
Multi-Scale Coupling Test Setup (Matrix Formulation)
"""

import os
import sys

sys.path.insert(1, os.path.join(sys.path[0], ".."))
from pyloggrid.Libs.singlethread_numpy import np
np.zeros(0)

from pyloggrid.Libs.custom_logger import setup_custom_logger
from pyloggrid.LogGrid.Framework import Grid, Solver
from pyloggrid.LogGrid.Coupling import CouplingManager, get_coupling_bounds
from scipy.special import jv

logger = setup_custom_logger(__name__)

# =============================================================================
# EQUATIONS
# =============================================================================
def equation_nonlinear(_: float, grid: Grid, _simu_params: dict) -> dict[str, np.ndarray]:
    M = grid.maths
    ux, uy, uz = grid.field("ux", "uy", "uz")
    
    # Dealiasing applied strictly to the DNS grid.
    if grid.l_params.get("DNS", False):
        ux_d = M.initializeForDNS(ux) if hasattr(M, 'initializeForDNS') else ux
        uy_d = M.initializeForDNS(uy) if hasattr(M, 'initializeForDNS') else uy
        uz_d = M.initializeForDNS(uz) if hasattr(M, 'initializeForDNS') else uz
    else:
        ux_d, uy_d, uz_d = ux, uy, uz

    # Evolution
    uxdxux, uydyux, uzdzux, uxdxuy, uydyuy, uzdzuy, uxdxuz, uydyuz, uzdzuz = M.convolve_batch(
        (
            (ux_d, M.dx * ux),
            (uy_d, M.dy * ux),
            (uz_d, M.dz * ux),
            (ux_d, M.dx * uy),
            (uy_d, M.dy * uy),
            (uz_d, M.dz * uy),
            (ux_d, M.dx * uz),
            (uy_d, M.dy * uz),
            (uz_d, M.dz * uz),
        )
    )

    # Evolution w/o pressure
    dux_dt = -uxdxux - uydyux - uzdzux
    duy_dt = -uxdxuy - uydyuy - uzdzuy
    duz_dt = -uxdxuz - uydyuz - uzdzuz

    # Add pressure
    dux_dt, duy_dt, duz_dt = grid.maths.P_projector([dux_dt, duy_dt, duz_dt])
    
    return {"ux": dux_dt, "uy": duy_dt, "uz": duz_dt}

def equation_linear(_t: float, grid: Grid, simu_params: dict) -> dict[str, np.ndarray]:
    M = grid.maths
    Re = simu_params["Re"]
    if Re is None:
        visc = np.zeros_like(M.laplacian)
    else:
        visc = M.laplacian / Re
    
    return {"ux": visc, "uy": visc, "uz": visc}

# =============================================================================
# INITIAL CONDITIONS
# =============================================================================
def ic_kida_dns(fields: dict[str, np.ndarray], grid: Grid, _simu_params: dict) -> dict[str, np.ndarray]:
    grid = grid.to_new_size_empty(N_dns)
    ks = grid.ks_modulus
    kx, ky, kz = grid.ks
    
    # print('DNS', np.unique(kx))
    
    R = 0.1
    delta_0 = 0.01
    wx, wy, wz = np.zeros_like(grid.ks, dtype=complex)
    u0 = np.exp(-((kx*delta_0)**2 + (ky*delta_0)**2 + (kz*delta_0)**2)/2)
    s_0 = 0.1 + R 
    
    nx, ny, nz = -1, 0, -1
    n = np.sqrt(nx**2+ny**2+nz**2)
    nx /= n
    ny /= n
    nz /= n
    
    kx1 = ny*kz-nz*ky
    ky1 = nz*kx-nx*kz
    kz1 = nx*ky-ny*kx
    
    w1x = 1j*jv(1,R*np.sqrt(kx1**2+ky1**2+kz1**2))*kx1/np.sqrt(kx**2+ky**2+kz**2) * u0 * (np.cos(kz * s_0) + 1j * np.sin(kz * s_0))
    w1y = 1j*jv(1,R*np.sqrt(kx1**2+ky1**2+kz1**2))*ky1/np.sqrt(kx**2+ky**2+kz**2) * u0 * (np.cos(kz * s_0) + 1j * np.sin(kz * s_0))
    w1z = 1j*jv(1,R*np.sqrt(kx1**2+ky1**2+kz1**2))*kz1/np.sqrt(kx**2+ky**2+kz**2) * u0 * (np.cos(kz * s_0) + 1j * np.sin(kz * s_0))
    
    wx += w1x
    wy += w1y
    wz += w1z
    
    nx, ny, nz = -1, 0, 1
    n = np.sqrt(nx**2+ny**2+nz**2)
    nx /= n
    ny /= n
    nz /= n
    
    kx1 = ny*kz-nz*ky
    ky1 = nz*kx-nx*kz
    kz1 = nx*ky-ny*kx
    
    w2x = 1j*jv(1,R*np.sqrt(kx1**2+ky1**2+kz1**2))*kx1/np.sqrt(kx**2+ky**2+kz**2) * u0 * (np.cos(kz * s_0) - 1j * np.sin(kz * s_0))
    w2y = 1j*jv(1,R*np.sqrt(kx1**2+ky1**2+kz1**2))*ky1/np.sqrt(kx**2+ky**2+kz**2) * u0 * (np.cos(kz * s_0) - 1j * np.sin(kz * s_0))
    w2z = 1j*jv(1,R*np.sqrt(kx1**2+ky1**2+kz1**2))*kz1/np.sqrt(kx**2+ky**2+kz**2) * u0 * (np.cos(kz * s_0) - 1j * np.sin(kz * s_0))
    
    wx += w2x
    wy += w2y
    wz += w2z
    
    wx = np.nan_to_num(wx)
    wy = np.nan_to_num(wy)
    wz = np.nan_to_num(wz)
    
    ux, uy, uz = grid.maths.rot3D_inv([wx, wy, wz])
    
    # ux, uy, uz = np.zeros_like(grid.ks, dtype=complex)
    
    fields["ux"] = ux
    fields["uy"] = uy
    fields["uz"] = uz
    return fields

def ic_kida_ll(fields: dict[str, np.ndarray], grid: Grid, _simu_params: dict) -> dict[str, np.ndarray]:
    grid = grid.to_new_size_empty(N_ll)
    ks = grid.ks_modulus
    kx, ky, kz = grid.ks
    
    # print('LL', np.unique(kx))
    
    R = 0.1
    delta_0 = 0.01
    wx, wy, wz = np.zeros_like(grid.ks, dtype=complex)
    u0 = np.exp(-((kx*delta_0)**2 + (ky*delta_0)**2 + (kz*delta_0)**2)/2)
    s_0 = 0.1 + R 
    
    nx, ny, nz = -1, 0, -1
    n = np.sqrt(nx**2+ny**2+nz**2)
    nx /= n
    ny /= n
    nz /= n
    
    kx1 = ny*kz-nz*ky
    ky1 = nz*kx-nx*kz
    kz1 = nx*ky-ny*kx
    
    w1x = 1j*jv(1,R*np.sqrt(kx1**2+ky1**2+kz1**2))*kx1/np.sqrt(kx**2+ky**2+kz**2) * u0 * (np.cos(kz * s_0) + 1j * np.sin(kz * s_0))
    w1y = 1j*jv(1,R*np.sqrt(kx1**2+ky1**2+kz1**2))*ky1/np.sqrt(kx**2+ky**2+kz**2) * u0 * (np.cos(kz * s_0) + 1j * np.sin(kz * s_0))
    w1z = 1j*jv(1,R*np.sqrt(kx1**2+ky1**2+kz1**2))*kz1/np.sqrt(kx**2+ky**2+kz**2) * u0 * (np.cos(kz * s_0) + 1j * np.sin(kz * s_0))
    
    wx += w1x
    wy += w1y
    wz += w1z
    
    nx, ny, nz = -1, 0, 1
    n = np.sqrt(nx**2+ny**2+nz**2)
    nx /= n
    ny /= n
    nz /= n
    
    kx1 = ny*kz-nz*ky
    ky1 = nz*kx-nx*kz
    kz1 = nx*ky-ny*kx
    
    w2x = 1j*jv(1,R*np.sqrt(kx1**2+ky1**2+kz1**2))*kx1/np.sqrt(kx**2+ky**2+kz**2) * u0 * (np.cos(kz * s_0) - 1j * np.sin(kz * s_0))
    w2y = 1j*jv(1,R*np.sqrt(kx1**2+ky1**2+kz1**2))*ky1/np.sqrt(kx**2+ky**2+kz**2) * u0 * (np.cos(kz * s_0) - 1j * np.sin(kz * s_0))
    w2z = 1j*jv(1,R*np.sqrt(kx1**2+ky1**2+kz1**2))*kz1/np.sqrt(kx**2+ky**2+kz**2) * u0 * (np.cos(kz * s_0) - 1j * np.sin(kz * s_0))
    
    wx += w2x
    wy += w2y
    wz += w2z
    
    wx = np.nan_to_num(wx)
    wy = np.nan_to_num(wy)
    wz = np.nan_to_num(wz)
    
    ux, uy, uz = grid.maths.rot3D_inv([wx, wy, wz])
    
    ux, uy, uz = np.zeros_like(grid.ks, dtype=complex)
    
    # def spectrum_Ex(fields: dict, k: np.ndarray) -> float:
        # """Velocity energy"""
        # # ux = fields["ux"]
        # print(np.shape(k), np.sum(k), np.max(np.abs(ux[k])**2))
        # return np.abs(ux[k]) ** 2
    
    # print(grid.physics.spectrum(spectrum_Ex))
    # raise SystemError

    fields["ux"] = ux
    fields["uy"] = uy
    fields["uz"] = uz
    return fields

def update_gridsize(grid: Grid) -> int | None:
    """update the grid size based on the fraction of energy contained in the outermost layers"""
    E = grid.physics.energy()
    ux, uy, uz = grid.field("ux", "uy", "uz")
    mask = grid.ks_modulus >= grid.k_min * grid.l ** (grid.N_points - 1)
    comp = np.max(np.abs(ux[mask]) + np.abs(uy[mask]) + np.abs(uz[mask]))
    if comp / np.sqrt(E) > 1e-200:
        return grid.N_points + 1
    if comp / np.sqrt(E) < 1e-400 and grid.N_points > 5:
        return grid.N_points - 1

# =============================================================================
# MAIN PARAMETERS
# =============================================================================
Re = None
D = 3
fields = ["ux", "uy", "uz"]
k0_dns = True
k0_ll = False
n_threads = 4
loadfromsave = False

N_dns = 20
N_ll = 30

end_time = 5
save_one_in = 10
dt_fixed = 1e-4

Smagorinsky_coefficient = 0.02 # Add Smagorinsky damping

path_dns = "CouplingTest/Kida_DNS_Euler"#+str(Re)+"_"+str(Smagorinsky_coefficient)
path_ll  = "CouplingTest/Kida_LL_Euler"#+str(Re)+"_"+str(Smagorinsky_coefficient)

# =============================================================================
# SOLVER CONFIGURATIONS
# =============================================================================
logger.info("--- Configuring Large Scales Solver (DNS) ---")
simu_params_dns = {"Re": Re, "k0": k0_dns}
l_params_dns = {"DNS": True, "smag_coeff": Smagorinsky_coefficient} 

if loadfromsave:
    ic_kida_dns = "loadfromsave"
    ic_kida_ll = "loadfromsave"

# Clear folder befor running sim
if not loadfromsave:
	os.system('rm -rf ' + path_dns)
	os.system('rm -rf ' + path_ll)

solver_dns = Solver(fields_names=fields, equation_nl=equation_nonlinear, equation_l=equation_linear,
                    D=D, l_params=l_params_dns, simu_params=simu_params_dns, 
                    n_threads=n_threads, k0=k0_dns)

logger.info("--- Configuring Small Scales Solver (Log-Lattice) ---")
simu_params_ll = {"Re": Re, "k0": k0_ll}
l_params_ll = {"plastic": False, "a": 1, "b": 2}

kmin_ll, k_cut = get_coupling_bounds(N_dns=N_dns, l_params_ll=l_params_ll)
# kmin_ll /= (1 + np.sqrt(5))/2
# kmin_ll = 2*np.pi

logger.info(f"Coupling Interface determined at k_cut = {k_cut:.4f}")
logger.info(f"Log-Lattice k_min adjusted to {kmin_ll:.4f}")

solver_ll = Solver(fields_names=fields, equation_nl=equation_nonlinear, equation_l=equation_linear,
                   D=D, l_params=l_params_ll, simu_params=simu_params_ll,
                   n_threads=n_threads, k0=k0_ll, k_min=kmin_ll)

# =============================================================================
# ACTIVATE MATRIX TWO-WAY COUPLING
# =============================================================================
logger.info("--- Initializing Coupling Manager ---")
# analyze_file_path = os.path.join(path_dns, f"coupling_data_Re{Re:.0e}_Ndns{N_dns}.npz")
analyze_file_path = os.path.join(path_dns, f"coupling_data_Euler_Ndns{N_dns}.npz")
coupler_manager = CouplingManager(epsilon_frac=0.5, save_filename=analyze_file_path)

# =============================================================================
# RUN SYNCHRONIZED SIMULATION
# =============================================================================
end_simulation = {"t": end_time}
dt_params = {"dt0": dt_fixed, "dtmin": dt_fixed, "dtmax": dt_fixed}

logger.info("--- Executing Synchronized Coupled Simulation ---")

solver_dns.solve_synchronised(
    other_solver=solver_ll,
    save_path=path_dns,
    other_save_path=path_ll,
    initial_conditions=ic_kida_dns,
    other_initial_conditions=ic_kida_ll,
    dt_params=dt_params,
    end_simulation=end_simulation,
    save_one_in=save_one_in,
    # update_gridsize_cb=update_gridsize,
    update_gridsize_cb=None,
    solver="ETD4RK",
    coupler=coupler_manager
    # coupler=None
)
