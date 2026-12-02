"""
Multi-Scale Coupling Manager (Two-Way LES/DNS <-> Log-Lattice).
"""

import os #!!! To analyze the coupling energy transfer 
import numpy as np

def get_coupling_bounds(N_dns: int, l_params_ll: dict) -> tuple[float, float]:
    """
    Calculates exact geometric bounds for DNS-LL coupling on Cartesian cubic grids.

    Args:
        N_dns: Linear size of the DNS Cartesian grid.
        l_params_ll: Logarithmic scaling parameters dictionary.

    Returns:
        tuple: (k_min_ll, k_c)
    """
    from pyloggrid.LogGrid.Grid import Grid
    # Create dummy DNS grid to find the outer Cartesian face boundary wavenumber (k_c)
    dummy_dns = Grid(D=3, l_params={"DNS": True}, N_points=N_dns, fields_name=["ux"], n_threads=1, k0=True)
    k_c = float(np.max(np.abs(dummy_dns.ks[0])))
    # Log-Lattice small scale grid starts strictly at k_c
    k_min_ll = k_c
    return k_min_ll, k_c

class CouplingManager:
    """
    Class for the Matrix-based Multi-Scale coupling between DNS (Large Scales) 
    and Log-Lattice (Small Scales).
    """
    def __init__(self, epsilon_frac: float = 0.5, save_filename: str = "coupling_diagnostics.npz"):
        self.epsilon_frac = epsilon_frac
        self.save_filename = save_filename
        self.grid_dns = None
        self.grid_ll = None
        self.k_c = None
        self.epsilon = None
        self.dns_shell_mask = None
        self.idx_dns_shell = None

        # Diagnostic History Registry
        self.history = {
            "step": [],
            "t": [],
            "norm_M_LL": [],
            "norm_M_LS": [],
            "half_trace_M_LL": [],
            "half_trace_M_LS": [],
            "P_dns_raw": [],
            "P_dns_proj": [],
            "P_ll_raw": [],
            "P_ll_proj": [],
            "net_raw": [],
            "net_proj": []
        }
        self.step_counter = 0
        
    def get_shell_vertices(self, npts, shell):
        n_shells = (npts + 1) // 2
        
        outer_shell = n_shells - 1 - shell
        lo, hi = outer_shell, npts - 1 - outer_shell
        c = np.array([lo, hi])
        i, j, k = np.meshgrid(c, c, c, indexing='ij')
        return i.ravel(), j.ravel(), k.ravel()

    def build_mappings(self, grid_dns, grid_ll) -> None:
        """
        Binds solvers and prepares interface node masks for the DNS boundary layer.
        """
        self.grid_dns = grid_dns
        self.grid_ll = grid_ll

        # 1. Determine exact Cartesian face wavenumber k_c
        kx_dns = self.grid_dns.ks[0]
        self.k_c = float(np.max(np.abs(kx_dns)))

        k_mod_dns = self.grid_dns.ks_modulus
        k_min_dns = float(np.min(k_mod_dns[k_mod_dns > 0]))
        self.epsilon = self.epsilon_frac * k_min_dns

        # 2. Identify 3D mask for DNS outer boundary interface nodes (K in Interface)
        kx, ky, kz = self.grid_dns.ks
        k_max_dns = np.maximum(np.maximum(np.abs(kx), np.abs(ky)), np.abs(kz))
        
        self.dns_shell_mask = (np.abs(k_max_dns - self.k_c) <= self.epsilon) & (kx >= 0)
        self.idx_dns_shell = np.where(self.dns_shell_mask.ravel())[0]

        #============================ ONLY FOR GRID VISUALIZATION ==================================
        # 3. Identify Log-Lattice Level 0 coupling cage nodes
        kx_ll, ky_ll, kz_ll = [k.ravel() for k in self.grid_ll.ks]
        k_max_ll = np.maximum(np.maximum(np.abs(kx_ll), np.abs(ky_ll)), np.abs(kz_ll))
        self.idx_ll_shell = np.where((np.abs(k_max_ll - self.k_c) < 1e-2) & (kx_ll >= 0))[0]
        #===========================================================================================

        print(f"[CouplingManager] Bound grids. Interface k_c={self.k_c:.4f} | DNS Boundary Nodes: {len(self.idx_dns_shell)} | LL Cage Nodes: {len(self.idx_ll_shell)}")

    def view_coupling_topology(self) -> None:
        """
        3D visualization displaying strictly the DNS boundary nodes and Log-Lattice 
        cage nodes forming the matrix coupling interface.
        """
        import matplotlib
        matplotlib.use('TkAgg')
        from matplotlib import pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D

        kx_dns, ky_dns, kz_dns = [k.ravel() for k in self.grid_dns.ks]
        kx_ll, ky_ll, kz_ll = [k.ravel() for k in self.grid_ll.ks]

        fig = plt.figure(figsize=(9, 8))
        ax = fig.add_subplot(111, projection='3d')

        ax.scatter(kx_dns[self.idx_dns_shell], ky_dns[self.idx_dns_shell], kz_dns[self.idx_dns_shell],
                   c='red', marker='.', s=25, alpha=0.6, label='DNS Boundary Nodes')

        if len(self.idx_ll_shell) > 0:
            ax.scatter(kx_ll[self.idx_ll_shell], ky_ll[self.idx_ll_shell], kz_ll[self.idx_ll_shell],
                       c='blue', marker='o', s=80, depthshade=False, label='LL Coupling Cage')

        ax.set_title(f"3D Matrix Coupling Interface Topology ($k_c = {self.k_c:.2f}$)")
        ax.set_xlabel(r'$k_x$')
        ax.set_ylabel(r'$k_y$')
        ax.set_zlabel(r'$k_z$')

        max_limit = self.k_c * 1.2
        ax.set_xlim(-0.1 * max_limit, max_limit)
        ax.set_ylim(-max_limit, max_limit)
        ax.set_zlim(-max_limit, max_limit)
        ax.set_box_aspect([1.1, 2.0, 2.0])
        ax.legend(loc='upper right', fontsize=10)

        plt.show()    
    
    def compute_M_LL(self, grid_ll) -> np.ndarray:
        """
        Computes the 3x3 Small-Scale Stress Tensor (M_LL) aggregated over ALL Log-Lattice modes:
        M_LL[i, j] = sum_{k in LL} u_i(k) * conj(u_j(k))
        """
        ux, uy, uz = grid_ll.field("ux", "uy", "uz")
        u = [ux.ravel(), uy.ravel(), uz.ravel()]

        M_LL = np.zeros((3, 3), dtype=complex)
        for i in range(3):
            for j in range(3):
                M_LL[i, j] = np.sum(u[i] * np.conj(u[j]))
        return M_LL

    def compute_M_LS(self, grid_dns, grid_ll) -> np.ndarray:
        """
        Computes the 3x3 Large-Scale Rate Tensor (M_LS) from DNS interface boundary modes:
        M_LS[i, j] = sum_{K in Interface} K_j * conj(U_i(K))
        """
        kx, ky, kz = [k.ravel() for k in grid_dns.ks]
        ux, uy, uz = [f.ravel() for f in [grid_dns.fields["ux"], grid_dns.fields["uy"], grid_dns.fields["uz"]]]
        
        idx = np.where(self.grid_dns.shell_pts[-1][0].ravel())[0]

        # idx = self.idx_dns_shell
        # ----------------------------- #
        # 07/11/2026 - This was removed as
        # the feedback is computed over 
        # all DNS shells
        # K = [kx[idx], ky[idx], kz[idx]]
        # U = [ux[idx], uy[idx], uz[idx]]
        # ----------------------------- #
        
        K = [kx, ky, kz]
        U = [ux, uy, uz]
        
        M_LS = np.zeros((3, 3), dtype=complex)
        for i in range(3):
            for j in range(3):
                M_LS[i, j] = np.sum(np.conj(U[i]) * K[j])
        
        return M_LS

    def compute_M_LS_aliasing(self, grid_dns) -> np.ndarray:
        """
        Computes the 3x3 Large-Scale Stress Tensor (M_LL_alias) 
        """
        ux, uy, uz = [f for f in [grid_dns.fields["ux"], grid_dns.fields["uy"], grid_dns.fields["uz"]]]
        
        idx_DNS = self.get_shell_vertices(np.shape(ux)[0]//2, int(np.shape(ux)[0]//2))
        idx_DNS_m1 = self.get_shell_vertices(np.shape(ux)[0]//2, int((np.shape(ux)[0]//2)-1))
        
        U_kc = [ux[idx_DNS].ravel(), uy[idx_DNS].ravel(), uz[idx_DNS].ravel()]
        U_kcm1 = [ux[idx_DNS_m1].ravel(), uy[idx_DNS_m1].ravel(), uz[idx_DNS_m1].ravel()]

        M_LL_alias = np.zeros((3, 3), dtype=complex)
        for i in range(3):
            for j in range(3):
                M_LL_alias[i, j] = np.sum(U_kc[j] * U_kcm1[i])
                M_LL_alias[i, j] += np.sum(U_kcm1[j] * U_kc[i])
        return M_LL_alias
    
    def compute_reprojection(self, grid_dns, grid_ll) -> np.ndarray:
        
        # Simple reprojection with vertices of the cube
        
        ux_D, uy_D, uz_D = [f for f in [grid_dns.fields["ux"], grid_dns.fields["uy"], grid_dns.fields["uz"]]]
        ux_LL, uy_LL, uz_LL = [f for f in [grid_ll.fields["ux"], grid_ll.fields["uy"], grid_ll.fields["uz"]]]
        
        # print(np.shape(ux_D))
        # print(np.shape(ux_LL))
        
        idx_DNS = self.get_shell_vertices(np.shape(ux_D)[0]//2, int(np.shape(ux_D)[0]//2))
        
        # Expand the LL grids
        N = np.shape(ux_LL)[0]
        UX = np.zeros((2*N,2*N,2*N),dtype=complex)
        UY = np.zeros((2*N,2*N,2*N),dtype=complex)
        UZ = np.zeros((2*N,2*N,2*N),dtype=complex)
        UX[N:] = ux_LL
        UY[N:] = uy_LL
        UZ[N:] = uz_LL
        UX[:N] = ux_LL[::-1].conj()
        UY[:N] = uy_LL[::-1].conj()
        UZ[:N] = uz_LL[::-1].conj()
        
        idx_LL = self.get_shell_vertices(np.shape(UX)[0], 0)
        
        UX[idx_LL] = ux_D[idx_DNS]
        UY[idx_LL] = uy_D[idx_DNS]
        UZ[idx_LL] = uz_D[idx_DNS]
        
        return UX[N:], UY[N:], UZ[N:]
    
    def record_diagnostics(self, t: float, M_LL: np.ndarray, M_LS: np.ndarray, 
                           P_dns_raw: float, P_dns_proj: float, 
                           P_ll_raw: float, P_ll_proj: float) -> None:
        norm_M_LL = float(np.linalg.norm(M_LL))
        norm_M_LS = float(np.linalg.norm(M_LS))
        
        # Compute half of the trace for both matrices (kinetic energy)
        half_trace_M_LL = float(0.5 * np.real(np.trace(M_LL)))
        half_trace_M_LS = float(0.5 * np.real(np.trace(M_LS)))

        net_raw = P_dns_raw + P_ll_raw
        net_proj = P_dns_proj + P_ll_proj

        self.history["step"].append(self.step_counter)
        self.history["t"].append(t)
        self.history["norm_M_LL"].append(norm_M_LL)
        self.history["norm_M_LS"].append(norm_M_LS)
        self.history["half_trace_M_LL"].append(half_trace_M_LL)
        self.history["half_trace_M_LS"].append(half_trace_M_LS)
        self.history["P_dns_raw"].append(P_dns_raw)
        self.history["P_dns_proj"].append(P_dns_proj)
        self.history["P_ll_raw"].append(P_ll_raw)
        self.history["P_ll_proj"].append(P_ll_proj)
        self.history["net_raw"].append(net_raw)
        self.history["net_proj"].append(net_proj)

        self.step_counter += 1

        np.savez(self.save_filename, **{k: np.array(v) for k, v in self.history.items()})

    def apply_coupling_wrappers(self, solver_dns, solver_ll) -> None:
        original_dns_nl = solver_dns.equation_nl
        original_ll_nl = solver_ll.equation_nl

        def coupled_dns_nl(t: float, grid, params: dict) -> dict[str, np.ndarray]: # This works
            du_dt = original_dns_nl(t, grid, params)
            M_LL = self.compute_M_LL(solver_ll.grid)

            kx, ky, kz = grid.ks
            f_x_raw = 1j * (M_LL[0, 0] * kx + M_LL[0, 1] * ky + M_LL[0, 2] * kz)
            f_y_raw = 1j * (M_LL[1, 0] * kx + M_LL[1, 1] * ky + M_LL[1, 2] * kz)
            f_z_raw = 1j * (M_LL[2, 0] * kx + M_LL[2, 1] * ky + M_LL[2, 2] * kz)

            f_x_dns = np.zeros_like(f_x_raw)
            f_y_dns = np.zeros_like(f_y_raw)
            f_z_dns = np.zeros_like(f_z_raw)
            
            Ux, Uy, Uz = grid.fields["ux"], grid.fields["uy"], grid.fields["uz"]

            # 1. Raw Power of Coupling Force ONLY
            P_dns_raw = float(np.real(np.sum(np.conj(Ux) * f_x_dns + np.conj(Uy) * f_y_dns + np.conj(Uz) * f_z_dns)))

            # 2. Project ONLY the coupling force through the Leray Projector for diagnostics
            f_proj_x, f_proj_y, f_proj_z = grid.maths.P_projector([f_x_dns, f_y_dns, f_z_dns])
            
            # 3. Correct Projected Power of Coupling Force ONLY
            P_dns_proj = float(np.real(np.sum(np.conj(Ux)[self.dns_shell_mask] * f_proj_x[self.dns_shell_mask] + 
                                              np.conj(Uy)[self.dns_shell_mask] * f_proj_y[self.dns_shell_mask] + 
                                              np.conj(Uz)[self.dns_shell_mask] * f_proj_z[self.dns_shell_mask])))

            # Add force to the RHS evolution
            # print(np.max(np.sqrt(f_x_raw**2 + f_y_raw**2 + f_z_raw**2)))
            # print(np.max(np.sqrt(f_x_dns**2 + f_y_dns**2 + f_z_dns**2)))
            # raise SystemError
            
            # ---------------------------------------------------------- #
            # Add Smagorinsky damping if necessary
            # ---------------------------------------------------------- #
            
            if not grid.l_params["smag_coeff"] == 0:
            
                M = grid.maths
                
                # 1. Strain rate tensor S_ij in Fourier space
                Sxx, Syy, Szz = M.dx * Ux, M.dy * Uy, M.dz * Uz
                Sxy = 0.5 * (M.dx * Uy + M.dy * Ux)
                Sxz = 0.5 * (M.dx * Uz + M.dz * Ux)
                Syz = 0.5 * (M.dy * Uz + M.dz * Uy)

                # 2. Transform to physical space using PyLogGrid secure de-aliasing
                Sxx_r = M.initializeForDNS(Sxx)
                Syy_r = M.initializeForDNS(Syy)
                Szz_r = M.initializeForDNS(Szz)
                Sxy_r = M.initializeForDNS(Sxy)
                Sxz_r = M.initializeForDNS(Sxz)
                Syz_r = M.initializeForDNS(Syz)

                # 3. Strain magnitude |S| in physical space
                # Using 2.0 as per standard definition |S| = sqrt(2 * S_ij * S_ij)
                S_mag_r = np.sqrt(2 * (Sxx_r**2 + Syy_r**2 + Szz_r**2 + 2*Sxy_r**2 + 2*Sxz_r**2 + 2*Syz_r**2))

                # 4. Eddy viscosity in physical space
                Cs = grid.l_params["smag_coeff"]
                Delta = grid.k_min / np.shape(kx)[0]
                Cs_Delta = Cs * Delta
                nu_t_r = 2.0 * (Cs_Delta**2) * S_mag_r

                # 5. SGS stress tensor convolution
                # M.convolvePS_semi takes (Physical_Field, Fourier_Field) and safely returns 
                # the multiplication back to the exact truncated Fourier space (shape 33).
                tau_xx = M.convolvePS_semi(nu_t_r, Sxx)
                tau_yy = M.convolvePS_semi(nu_t_r, Syy)
                tau_zz = M.convolvePS_semi(nu_t_r, Szz)
                tau_xy = M.convolvePS_semi(nu_t_r, Sxy)
                tau_xz = M.convolvePS_semi(nu_t_r, Sxz)
                tau_yz = M.convolvePS_semi(nu_t_r, Syz)

                # 6. Add divergence of tau_ij to Navier-Stokes
                f_x_dns += M.dx * tau_xx + M.dy * tau_xy + M.dz * tau_xz
                f_y_dns += M.dx * tau_xy + M.dy * tau_yy + M.dz * tau_yz
                f_z_dns += M.dx * tau_xz + M.dy * tau_yz + M.dz * tau_zz
            
            h = 1
            du_dt["ux"] += h * f_x_dns
            du_dt["uy"] += h * f_y_dns
            du_dt["uz"] += h * f_z_dns

            # Project complete RHS for Navier-Stokes divergence-free evolution
            du_dt["ux"], du_dt["uy"], du_dt["uz"] = grid.maths.P_projector([du_dt["ux"], du_dt["uy"], du_dt["uz"]])

            self._temp_P_dns_raw = P_dns_raw
            self._temp_P_dns_proj = P_dns_proj
            self._temp_M_LL = M_LL
            return du_dt
        
        def coupled_ll_nl(t: float, grid, params: dict) -> dict[str, np.ndarray]:
            
            # ---------------------------------------------------------- #
            # Reprojecting the velocity from the DNS last shell to LL
            # first shell
            # ---------------------------------------------------------- #
            
            ux, uy, uz = self.compute_reprojection(solver_dns.grid, solver_ll.grid)
            solver_ll.grid.fields["ux"] = ux
            solver_ll.grid.fields["uy"] = uy
            solver_ll.grid.fields["uz"] = uz
            
            du_dt = original_ll_nl(t, grid, params)
            M_LS = self.compute_M_LS(solver_dns.grid, solver_ll.grid)

            ux, uy, uz = grid.field("ux", "uy", "uz")
            kx, ky, kz = grid.ks
            f_x_ll = -1j * (M_LS[0, 0] * ux + M_LS[0, 1] * uy + M_LS[0, 2] * uz)
            f_y_ll = -1j * (M_LS[1, 0] * ux + M_LS[1, 1] * uy + M_LS[1, 2] * uz)
            f_z_ll = -1j * (M_LS[2, 0] * ux + M_LS[2, 1] * uy + M_LS[2, 2] * uz)
            
            # ---------------------------------------------------------- #
            # Adding the transport term
            # ---------------------------------------------------------- #
            
            Ux = solver_dns.grid.field("ux")
            Uy = solver_dns.grid.field("uy")
            Uz = solver_dns.grid.field("uz")
            
            Ux_sum = np.sum(np.conj(Ux))
            Uy_sum = np.sum(np.conj(Uy))
            Uz_sum = np.sum(np.conj(Uz))
            
            f_x_ll += -1j * Ux_sum * kx * ux
            f_y_ll += -1j * Uy_sum * ky * uy
            f_z_ll += -1j * Uz_sum * kz * uz
            
            # ---------------------------------------------------------- #
            # Adding the aliasing term
            # ---------------------------------------------------------- #
            
            Ux = solver_dns.grid.field("ux")
            Uy = solver_dns.grid.field("uy")
            Uz = solver_dns.grid.field("uz")
            
            Ux_sum = np.sum(np.conj(Ux))
            Uy_sum = np.sum(np.conj(Uy))
            Uz_sum = np.sum(np.conj(Uz))
            
            f_x_ll += 1j * Ux_sum * kx * ux
            f_y_ll += 1j * Uy_sum * ky * uy
            f_z_ll += 1j * Uz_sum * kz * uz
            
            M_LS_aliasing = self.compute_M_LS_aliasing(solver_dns.grid)
            
            f_x_ll_alias = 1j * (M_LS_aliasing[0, 0] * kx + M_LS_aliasing[0, 1] * ky + M_LS_aliasing[0, 2] * kz)
            f_y_ll_alias = 1j * (M_LS_aliasing[1, 0] * kx + M_LS_aliasing[1, 1] * ky + M_LS_aliasing[1, 2] * kz)
            f_z_ll_alias = 1j * (M_LS_aliasing[2, 0] * kx + M_LS_aliasing[2, 1] * ky + M_LS_aliasing[2, 2] * kz)
            
            # idx_kx = self.get_shell_vertices(np.shape(ux)[0]//2, 0)
            
            f_x_ll_alias[~self.grid_ll.shell_pts[2][0]] = 0j
            f_y_ll_alias[~self.grid_ll.shell_pts[2][0]] = 0j
            f_z_ll_alias[~self.grid_ll.shell_pts[2][0]] = 0j
            
            # f_x_ll_alias[self.grid_ll.shell_pts[1][0]] = 0j
            # f_y_ll_alias[self.grid_ll.shell_pts[1][0]] = 0j
            # f_z_ll_alias[self.grid_ll.shell_pts[1][0]] = 0j
            
            f_x_ll += f_x_ll_alias
            f_y_ll += f_y_ll_alias
            f_z_ll += f_z_ll_alias
            
            # ---------------------------------------------------------- #

            P_ll_raw = float(np.real(np.sum(np.conj(ux) * f_x_ll + np.conj(uy) * f_y_ll + np.conj(uz) * f_z_ll)))

            h = 1
            du_dt["ux"] += h * f_x_ll
            du_dt["uy"] += h * f_y_ll
            du_dt["uz"] += h * f_z_ll

            du_dt["ux"], du_dt["uy"], du_dt["uz"] = grid.maths.P_projector([du_dt["ux"], du_dt["uy"], du_dt["uz"]])

            P_ll_proj = float(np.real(np.sum(np.conj(ux) * du_dt["ux"] + 
                                             np.conj(uy) * du_dt["uy"] + 
                                             np.conj(uz) * du_dt["uz"])))

            self.record_diagnostics(
                t=t, 
                M_LL=self._temp_M_LL, 
                M_LS=M_LS, 
                P_dns_raw=self._temp_P_dns_raw, 
                P_dns_proj=self._temp_P_dns_proj, 
                P_ll_raw=P_ll_raw, 
                P_ll_proj=P_ll_proj
            )

            return du_dt
        
        solver_dns.equation_nl = coupled_dns_nl
        solver_ll.equation_nl = coupled_ll_nl
        
        abs_path = os.path.abspath(self.save_filename)
        print(f"[CouplingManager] Saving coupling diagnostics strictly to: '{abs_path}'")
