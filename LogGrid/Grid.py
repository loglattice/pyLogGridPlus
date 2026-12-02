"""
Class that directly handles the log grid & related maths
"""
import typing

if typing.TYPE_CHECKING:  # for Sphinx
    import numpy as np

    np.zeros(0)

from pyloggrid.Libs.singlethread_numpy import np

np.zeros(0)  # Do not remove - used to force singlethread_numpy to be imported before the other libraries when refactoring

import ctypes as ct
import logging
import math as libmath
import os
import pathlib
from typing import Callable, Iterable, Union

import numpy.ctypeslib as npct
import scipy.optimize
import scipy as sp

# noinspection PyProtectedMember
from numpy._typing import ArrayLike

import pyloggrid.LogGrid.compute_convolution_kernel as conv_kernel_generator
from pyloggrid.Libs.custom_logger import setup_custom_logger
from pyloggrid.Libs.misc import TimeTracker, bytes2human

logger = setup_custom_logger(__name__, level=logging.INFO)

convolver_c = npct.load_library("convolver_c.so", pathlib.Path(os.path.abspath(__file__)).parent)

def _setup_convolver_c(convolver_c) -> None:
    """Setup the imported C function. Important to avoid segfaults.
    We keep the convolver as an argument to allow importing this function elsewhere
    """

    npflags = ["C_CONTIGUOUS"]  # Require a C contiguous array in memory
    # noinspection PyTypeChecker
    ui32_1d_type = npct.ndpointer(dtype=np.uint32, ndim=1, flags=npflags)
    # noinspection PyTypeChecker
    complex_1d_type = npct.ndpointer(dtype=complex, ndim=1, flags=npflags)

    args = [ui32_1d_type, ct.c_uint32, complex_1d_type, complex_1d_type, complex_1d_type, ct.c_uint32]
    convolver_c.convolve.argtypes = args[:-1]
    convolver_c.convolve_omp.argtypes = args

    args = [
        ui32_1d_type,
        ct.c_uint32,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(ct.c_void_p),
        ct.c_uint32,
        ct.c_short,
        complex_1d_type,
    ]
    convolver_c.convolve_list_omp.argtypes = args
    convolver_c.convolve_list_batch_V2.argtypes = args
    convolver_c.convolve_list_batch_V3.argtypes = args
    convolver_c.convolve_list_batch_V4.argtypes = args
    convolver_c.convolve_list_batch_V2_omp.argtypes = args
    convolver_c.convolve_list_batch_V3_omp.argtypes = args
    convolver_c.convolve_list_batch_V4_omp.argtypes = args

    convolver_c.set_omp_threads.argtypes = [ct.c_uint32]


_setup_convolver_c(convolver_c)


class Grid:
    """Main class that handles the log grid"""

    def init_fields(self) -> None:
        """Creates the arrays corresponding to the field names"""
        dict_fields = {field: np.zeros(self.shape, dtype="complex") for field in self.fields_names}
        self.fields = dict_fields

    def get_l_from_params(self) -> float:
        """Sets the grid spacing from the grid's parameters.

        Returns:
            the grid spacing

        See :class:`pyoggrid.LogGrid.Framework.Solver` for more information.

        Reference:
            Campolina & Mailybaev 2020, *Fluid dynamics on logarithmic lattices*
        
        Modified [04/03/2026]:
			- Included additional grid spacing parameters
        """
        
        numInputs = 0
        
        # Plastic spacing
        if self.l_params.get("plastic"):
            print('l = 1.324.., plastic number spacing')
            numInputs += 1
            lvalue = 1.324717957244746025
        
        if self.l_params.get("dyadic"):
            print('l = 2, dyadic number spacing')
            numInputs += 1
            lvalue = 2
        
        if self.l_params.get("a") and self.l_params.get("b"):
            a, b = self.l_params["a"], self.l_params["b"]
            lvalue = float(scipy.optimize.fsolve(lambda x: x**b - x**a - 1, np.array(2))[0])
            print('l = ' + str(lvalue) + ', spacing obtained by solving lambda^b-lambda^a=1')
            numInputs += 1
            
            # lambda^b-lambda^a=1
            print('Solving lambda^b-lambda^a=1 with a:', a, 'and b:', b)
            assert int(a) == a and int(b) == b, "a, b should be integers"
            assert b > a, "grid parameter `b` should be greater than `a`"
            assert a > 0, "grid parameter `a` should be >0"
            assert libmath.gcd(a, b) == 1, "grid parameters `a, b` should be irreductible (gcd=1)"
            assert (a != 1 or b != 3) and (a != 4 or b != 5), "(a,b) = (1,3) or (4,5) correspond to plastic number solutions"
            # noinspection PyUnresolvedReferences
        
        if self.l_params.get("DNS") and not self.l_params.get("PRLL"):
            print('l = 1, linear spacing')
            numInputs += 1
            lvalue = 1
        
        if self.l_params.get("PRLL"):
            assert numInputs == 1, "log grid needs to be chosen/Invalid inputs"
            print('l = 1 and l = ' + str(lvalue) + ', Mixed grid spacing')
            numInputs += 1
		
        return lvalue
        
    def __init__(
        self,
        D: int,
        l_params: dict[str, Union[float, bool]],
        N_points: int,
        fields_name: list[str] = [],
        k_min: float = None,
        k0: np.ndarray = None,
        n_threads: int = None,
        parities: dict = {},
    ):
        """
        Args:
            D: space dimension
            l_params: params that define the grid spacing ``{a, b, plastic: bool}``. For ``l=2``, chose ``a=b=None``. ``plastic`` supercedes all other
            N_points: length of the grid among the smallest axis
            k_min: minimum k on the grid
            fields_name: name of the fields. Used for ordering
            k0: whether the mode ``k=0`` exists
            n_threads: number of threads used in convolutions
        """
        # default val
        if k_min is None:
            k_min = 2 * np.pi
        if n_threads is None:
            try:
                n_threads = int(len(os.sched_getaffinity(0)) * 0.5)
            except AttributeError:
                n_threads = 5

        self.D = D
        self.l_params = l_params
        self.l = self.get_l_from_params()
        logger.debug(f"Chose l={self.l} from params {self.l_params}")
        self.N_points = N_points
        self.k_min = k_min
        # if k0 is None or k0 == False:
        if k0 is None:
            self.k0 = np.zeros(D, dtype=int)
        elif type(k0) is bool or type(k0) is np.bool_:
            self.k0 = np.full(D, int(k0), dtype=int)
        else:
            assert len(k0) == D
            self.k0 = np.array(k0, dtype=int)
        self.ks_1D, self.ks_1D_mid, self.ks, self.ks_modulus = self.generate_points(k_min)
        self.shell_pts = np.zeros((self.ks_1D.size, 2), dtype=object)
        # print('ks1d', self.ks_1D, self.k0)
        # raise SystemError
        for i, k in enumerate(self.ks_1D):
            # print('k', k)
            if not self.l_params.get("DNS") and not self.l_params.get("PRLL") and not self.l_params.get("LES"):
                pts = (self.ks_modulus == 0) if k == 0 else (k <= self.ks_modulus) & (self.ks_modulus < self.l * k * 0.99)  # 0.99 to avoid overflow
            elif self.l_params.get("DNS"):
                pts = (self.ks_modulus == 0) if k == 0 else (k <= self.ks_modulus) & (self.ks_modulus < (i+1) * self.k_min * 0.99)  # 0.99 to avoid overflow
            elif self.l_params.get("PRLL") or self.l_params.get("LES"):
                if i < self.l_params.get("regular"):
                    pts = (self.ks_modulus == 0) if k == 0 else (k <= self.ks_modulus) & (self.ks_modulus < (i+1) * self.l_params.get("kmin_regular") * 0.99)  # 0.99 to avoid overflow
                    # print('reg', k, (i+1) * self.l_params.get("kmin_regular") * 0.99)
                else:
                    pts = (self.ks_modulus == 0) if k == 0 else (k <= self.ks_modulus) & (self.ks_modulus < self.l * k * 0.99)  # 0.99 to avoid overflow
                    # print(k, self.l * k * 0.99)
            self.shell_pts[i] = [pts, np.sum(pts)]
            # print(np.sum(pts))
            # print(np.sum(k <= self.ks_modulus), np.sum(self.ks_modulus < self.l * k * 0.99), np.sum(pts))
            # print(k, (i+1) * self.k_min * 0.99)
            # print(np.sum(pts))
            # print()
        # if not N_points == 1:
            # print('sum:', np.sum(self.shell_pts[:, 1]), 41**3)
            # raise SystemError
        self.k_nonzero = self.ks_modulus > 0
        self.maths = Maths(self, n_threads)
        self.physics = Physics(self)
        self.time_tracker: TimeTracker = TimeTracker()

        self.shape = self.ks[0].shape
        self.fields_names = fields_name
        self.fields = None
        self.init_fields()  # init fields with zeros

        self.L = 2 * np.pi / self.k_min
        self.V = self.L**self.D

        self.parities = parities
    
    def fibonacci_pts(self, n):
		
        fibonacci = []
        a, b = 0, 1
        for i in range(2+n): # 2 skips the first 1
            if i >= 2:
                fibonacci.append(a)
            a, b = b, a+b
		
        return fibonacci

    def generate_points(self, k_min: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Create the grid's wavevector arrays

        Args:
            k_min: the minimum wavevector

        Returns:
            (array of wave vectors along X axis ``[N,]``, logmean of array of wave vectors along X axis [N,], array of wave vectors ``[D, N, (2N, 2N)]``, array of wave vector modulus ``[N, (2N, 2N)]``)
        """
        D = self.D
        N = self.N_points
        l = self.l
        
        if self.l_params.get("PRLL") and not N == 1: # N == 1 on the first time step

            assert self.l_params.get("regular", False), "parameter 'regular' not provided in l_params"
            self.regular_grid_size = self.l_params.get("regular")
            
            # Logarithmic grid size is set as total grid size - regular grid size + regular grid overlaps
            # Estimate overlaps first
            points_ll = np.full(N, k_min)
            n = np.arange(N)
            points_ll *= l**n
            points_ll /= k_min
            
            points_reg = np.full(self.regular_grid_size, k_min)
            n = np.arange(self.regular_grid_size)
            points_reg *= n+1
            points_reg /= k_min
            
            self.overlappedPoints = np.sort(list(set(points_ll) & set(points_reg)))
            nOverlaps = len(self.overlappedPoints)
            
            self.log_grid_size = N - self.l_params.get("regular") + nOverlaps
            assert self.log_grid_size != 0 and not self.log_grid_size < 0, "log grid size too small, choose larger grid size"
            
            # Generate the log grid first
            N = self.log_grid_size
            self.logPoints = points_ll[:N]
        
        elif self.l_params.get("LES") and not N == 1: # N == 1 on the first time step
            
            if not self.l_params.get("regular") == 0: # If 0, do regular log-lattice
                assert self.l_params.get("regular", False), "parameter 'regular' not provided in l_params"
            self.regular_grid_size = self.l_params.get("regular") #+ self.k0.any()
            print('Regular grid size:', self.regular_grid_size)
            
            # In the current proposal, there is only one overlap of the DNS grid with the log-lattice grid i.e., the last shell
            # So, log-grid size = total grid size - regular grid size
            
            if self.regular_grid_size == 0:
                self.log_grid_size = N - self.l_params.get("regular")  
            else:
                self.log_grid_size = N - self.l_params.get("regular") + 1 # The +1 is for the last shell overlap.
            print('Log grid size:', self.log_grid_size)
            assert self.log_grid_size != 0 and not self.log_grid_size < 0, "log grid size too small, choose larger grid size"
            
            # Generate the log grid first
            N = self.log_grid_size
            
            print('N is:', N)
            
            # Get the slice values. This is used later.            
            self.start_reg = self.N_points - self.regular_grid_size
            self.end_reg = self.N_points + self.regular_grid_size + self.k0.any()
            self.start_LES = self.start_reg + 1
            self.end_LES = self.end_reg - 1
            
            print('reg:', self.start_reg, self.end_reg)
            print('LES:', self.start_LES, self.end_LES)
        
        if self.l_params.get('LES'):    
            points = np.full(N, k_min * self.l_params.get("regular"))
        else:
            points = np.full(N, k_min)
        n = np.arange(N)
        if l == 1:
            points *= n+1
        else:
            points *= l**n
        # print(points/k_min)
        
        # points = np.array(self.fibonacci_pts(N))

        axes = []
        for i in range(D):
            ax = []
            if not self.l_params.get("DNS") and not self.l_params.get("PRLL") and not self.l_params.get("LES"):
            # if not self.l_params.get("PRLL") and not self.l_params.get("LES"):
                if i > 0: 
                    ax = list(-points[::-1])
            else:
                ax = list(-points[::-1])
            if self.k0[i]:
                ax += [0]
            ax += list(points)
            
            # If PRLL or LES, add the DNS grid with the specified kmin
            if (self.l_params.get("PRLL") or self.l_params.get("LES")) and not N == 1: # Skip first time step
                if not self.regular_grid_size == 0: # Add points only if regular grid exists
                    points_reg = np.full(self.regular_grid_size, self.l_params.get("kmin_regular"))
                    n = np.arange(self.regular_grid_size)
                    points_reg *= n+1
                    ax += list(points_reg)
                    ax += list(-points_reg[::-1])
                    ax = list(np.unique(ax)) # Unique weeds out repetition and ensures correct sorting
            
            # if not N == 1:
                # print(np.array(ax))
                # print(np.array(ax[16]))
                # print(np.array(ax[4:37]))
                # print(np.array(ax[5:36]))
                # print(len(np.array(ax)/k_min))
                # raise SystemError
            axes.append(np.array(ax))
        # if not N == 1:
            # print(np.array(ax))
        ks_space = np.array(np.meshgrid(*axes, indexing="ij"))
        ks_modulus = np.linalg.norm(ks_space, axis=0)
        print('ks_mod:', np.shape(ks_space))
        # raise SystemError
        
        # Check the grid
        
        # if not N == 1:
            
            # kx, ky, kz = ks_space
            # kx /= k_min
            # ky /= k_min
            # kz /= k_min
            
            # ks_alt = np.zeros_like(ks_space[0])
            # ks_alt[self.start_LES:self.end_LES, self.start_LES:self.end_LES, self.start_LES:self.end_LES] = 1
            
            # print(self.start_LES, self.end_LES)
            
            # import matplotlib.pyplot as plt
            # # from mpl_toolkits.mplot3d import Axes3D
            
            # # ax1 = plt.figure().add_subplot(1, 1, 1, projection='3d')
            # # # ax1.scatter(xx, yy, zz, c=np.ones(np.shape(coord_grid)))
            # # ax1.scatter(kx, ky, kz, c=ks_alt>0)
            # # plt.show()
            
            # ax1 = plt.figure().add_subplot()
            # # ax1.scatter(xx, yy, zz, c=np.ones(np.shape(coord_grid)))
            # ax1.scatter(kx[:, :, np.shape(kz)[2]//2], ky[:, :, np.shape(kz)[2]//2], c=ks_alt[:, :, np.shape(kz)[2]//2]>0)
            # plt.show()
            
            # raise SystemError
        
        if not N == 1 and (self.l_params.get("PRLL") or self.l_params.get("LES")):
            N = self.N_points # For PRRL, this is necessary
            ks_1D = np.zeros(N + self.k0.any())
            if not self.regular_grid_size == 0:
                ks_1D[int(self.k0.any()) :] = np.unique(list(points) + list(points_reg))
            else:
                print(len(points))
                print(len(ks_1D))
                ks_1D[int(self.k0.any()) :] = np.unique(list(points))
        else:
            ks_1D = np.zeros(N + self.k0.any())
            ks_1D[int(self.k0.any()) :] = points
            
        ks_1D_mid = np.zeros_like(ks_1D)
        for i, v in enumerate(ks_1D):
            if i + 1 == ks_1D.size:
                ks_1D_mid[i] = np.exp((np.log(v) + np.log(np.max(ks_modulus))) / 2)
            else:
                ks_1D_mid[i] = 0 if v == 0 else np.exp((np.log(v) + np.log(ks_1D[i + 1])) / 2)

        return ks_1D, ks_1D_mid, ks_space, ks_modulus

    def load_fields(self, fields: dict[str, np.ndarray]) -> "Grid":
        """Load fields from a grid of another dimension. If the new grid is smaller, discard outer fields. If bigger, set new fields to 0.

        Args:
            fields: fields from the previous grid. fields names must correspond for both grids, as well as ``k_min``.
        """
        for field_name, field in self.fields.items():
            if not self.l_params.get("DNS") and not self.l_params.get("PRLL") and not self.l_params.get("LES"):
                N2 = int(fields[field_name].shape[0] - self.k0[0])
                N = self.N_points
                if self.D == 1:
                    self.fields[field_name][: min(N2, N) + self.k0[0]] = fields[field_name][: min(N2, N) + self.k0[0]]
                elif self.D == 2:
                    self.fields[field_name][: min(N2, N) + self.k0[0], N - min(N2, N) : N + min(N2, N) + self.k0[1]] = fields[field_name][
                        : min(N2, N) + self.k0[0], N2 - min(N2, N) : N2 + min(N2, N) + self.k0[1]
                    ]
                elif self.D == 3:
                    self.fields[field_name][
                        : min(N2, N) + self.k0[0], N - min(N2, N) : N + min(N2, N) + self.k0[1], N - min(N2, N) : N + min(N2, N) + self.k0[2]
                    ] = fields[field_name][
                        : min(N2, N) + self.k0[0], N2 - min(N2, N) : N2 + min(N2, N) + self.k0[1], N2 - min(N2, N) : N2 + min(N2, N) + self.k0[2]
                    ]
            else:
                N2 = int(fields[field_name].shape[0] - self.k0[0])
                N2 = N2//2
                N = self.N_points
                if self.D == 1:
                    self.fields[field_name][N - min(N2, N) : N + min(N2, N) + self.k0[0]] = fields[field_name][N2 - min(N2, N) : N2 + min(N2, N) + self.k0[0]]
                elif self.D == 2:
                    self.fields[field_name][
                    N - min(N2, N) : N + min(N2, N) + self.k0[0], 
                    N - min(N2, N) : N + min(N2, N) + self.k0[1]
                    ] = fields[field_name][
                    N2 - min(N2, N) : N2 + min(N2, N) + self.k0[0], 
                    N2 - min(N2, N) : N2 + min(N2, N) + self.k0[1]
                    ]
                elif self.D == 3:
                    self.fields[field_name][
                      N - min(N2, N) : N + min(N2, N) + self.k0[0], 
                      N - min(N2, N) : N + min(N2, N) + self.k0[1], 
                      N - min(N2, N) : N + min(N2, N) + self.k0[2]
                    ] = fields[field_name][
                      N2 - min(N2, N) : N2 + min(N2, N) + self.k0[0], 
                      N2 - min(N2, N) : N2 + min(N2, N) + self.k0[1], 
                      N2 - min(N2, N) : N2 + min(N2, N) + self.k0[2]
                    ]
        # TODO case when the fields have different k0
        return self

    def enforce_grid_symmetry(self) -> None:
        """Force the ``f(-k)=f(k).conj`` symmetries along 0 axes for all fields"""
        self.maths.enforce_grid_symmetry_dict(self.fields)

    def field(self, *args) -> list[np.ndarray] | np.ndarray:
        """get fields by name"""
        return [self.fields[i] for i in args] if len(args) > 1 else self.fields[args[0]]

    def to_new_size(self, fields: dict) -> "Grid":
        """return a new grid with the same parameters as this one but a new size

        Args:
            fields: the new fields
        """
        N_points = next(iter(fields.values())).shape[0] - (1 if self.k0[0] else 0)
        if self.l_params.get("DNS") or self.l_params.get("PRLL") or self.l_params.get("LES"):
        # if self.l_params.get("PRLL") or self.l_params.get("LES"):
            N_points = N_points//2
        grid = self.to_new_size_empty(N_points)
        grid.fields = fields
        grid.time_tracker = self.time_tracker
        return grid

    def to_new_size_empty(self, N_points: int) -> "Grid":
        """return a new grid with the same parameters as this one but a new size, empty

        Args:
            N_points: the new size
        """
        grid = Grid(
            D=self.D,
            N_points=N_points,
            fields_name=self.fields_names,
            l_params=self.l_params,
            n_threads=self.maths.n_threads,
            k_min=self.k_min,
            k0=self.k0,
            parities=self.parities,
        )
        grid.time_tracker = self.time_tracker
        return grid

    def enforce_boundary_symmetry(self) -> None:
        """Force the f(-k_D) = sgn * f(k_D) symmetries. for all fields"""
        self.maths.enforce_boundary_symmetry_dict(self.fields)

class Maths:
    """Functions to perform maths on log grids

    Attributes:
        convolve_batch (Callable): Convolve a list of convolutions at once. More efficient that calling :func:`convolve` several times. Use as ``convolve_batch([(f0,g0), (f1,g1), ...])``
    """

    cached_conv_kernel = None

    def __init__(self, grid: "Grid", n_threads: int = 0):
        self.grid = grid
        self.n_threads = n_threads
        convolver_c.set_omp_threads(
            n_threads
        )  # In theory we want to minimize the number of calls to this (slow), but we're not supposed to regenerate this object each step so we should be ok
        self.convolve_c = (
            (lambda *args: convolver_c.convolve(*args[:-1])) if self.n_threads == 1 else convolver_c.convolve_omp
        )  # The omp version requires the output size as an extra argument
        self.convolve_c_batch_V = (
            {
                2: convolver_c.convolve_list_batch_V2,
                3: convolver_c.convolve_list_batch_V3,
                4: convolver_c.convolve_list_batch_V4,
            }
            if self.n_threads == 1
            else {
                2: convolver_c.convolve_list_batch_V2_omp,
                3: convolver_c.convolve_list_batch_V3_omp,
                4: convolver_c.convolve_list_batch_V4_omp,
            }
        )
        if not self.grid.l_params.get("DNS") and not self.grid.l_params.get("PRLL") and not self.grid.l_params.get("LES"):
            self.convolve_batch = self._convolve_batch_V if self.n_threads == 1 else self._convolve_batch_list  # list is faster when parallelized (for now)
            self.convolution_kernel = self.generate_convolution_kernel()  # Kernel for convolutions
        elif self.grid.l_params.get("DNS"):
            # self.convolve_batch = self._convolve_batch_pseudo_spectral
            self.convolve_batch = self.semi_convolve_batch_pseudo_spectral
        elif self.grid.l_params.get("PRLL"):
            self.convolve_batch = self._convolve_batch_PRLL
            self.convolution_kernel = self.generate_convolution_kernel() # Generate the convolution kernel
        elif self.grid.l_params.get("LES"):
            if not self.grid.N_points == 1:
                # self.convolve_batch = self._convolve_batch_LES_regular
            # else:
                # self.convolve_batch = self._convolve_batch_LES_regular
                self.convolution_kernel = self.generate_convolution_kernel()
                # print(self.convolution_kernel)
                
                # Generate a modified convolution kernel
                # From my understanding, the convolution kernel outputs an array [idx coord1 coord2 type_of_convolution]
                # The coord list is generated by midx_3d for 3D.
                # Keep the single grid approach. Generate the coord list with midx_3d and use shell_pts to isolate coords that should not undergo interactions.
                # Write a modified convolution kernel that checks for the coords that should not be interacted. This will work for both PRLL and LES.
    
    def midx_2d(self, a: int, b: int, ny: int) -> int:
        """Helper function to assign values to grid (2D)"""
        return (a * ny) + b

    def midx_3d(self, a: int, b: int, c: int, ny: int, nz: int) -> int:
        """Helper function to assign values to grid (3D)"""
        return (a * nz + b) * ny + c
        
    def generate_helper_grid_for_convolution(self, _type: str) -> np.ndarray:
        """ Returns the grid with assigned coord values used in compute_convolution_kernel.pyx """
        
        coord_grid = np.zeros_like(self.grid.ks[0], dtype = int)
        if _type == "1D":
            return np.arange(self.grid.ks[0].shape[0], dtype = int)
        elif _type == "2D":
            for i in range(self.grid.ks[0].shape[0]):
                for j in range(self.grid.ks[0].shape[1]):
                    coord_grid[i, j] += self.midx_2d(i, j, self.grid.ks[0].shape[1])
            return coord_grid
        elif _type == "3D":
            coord_grid = np.zeros((self.grid.ks[0].shape[0]//2 + self.grid.k0.any(), self.grid.ks[0].shape[1], self.grid.ks[0].shape[2]), dtype = int)
            for i in range(self.grid.ks[0].shape[0]//2 + self.grid.k0.any()):
                for j in range(self.grid.ks[0].shape[1]):
                    for k in range(self.grid.ks[0].shape[2]):
                        coord_grid[i, j, k] += self.midx_3d(i, j, k, self.grid.ks[0].shape[1], self.grid.ks[0].shape[2])
            return coord_grid
    
    def get_ignore_list_for_convolution(self, _type: str, _shells: list) -> list:
        """Get the ignore list to restrict convolution to specific shells"""
        coord_grid = self.generate_helper_grid_for_convolution('3D')
        coord_ignore_list = []
        coord_ignore_previous = []
        
        # Find out the ignore list shell-by-shell. Useful for PRLL. For LES, simply mask out the regular part of the grid.
        # Also for LES: the DNS grid needs to be ignored, except for the last shell
        N = self.grid.N_points
        reg = self.grid.regular_grid_size
        k0 = self.grid.k0.any()
        
        start_shell = N
        end_shell = N + k0
        
        for i in range(self.grid.shell_pts.shape[0]):
            
            print('Shell:', i)
            print(start_shell, end_shell)
            current_vals = coord_grid[start_shell:end_shell, start_shell:end_shell, start_shell:end_shell].flatten()
            if i == 0:
                coord_ignore_list.append(list(current_vals))
                coord_ignore_previous.append(current_vals)
            else:
                # remove the values from the previous shell
                if i == 1:
                    difference_vals = list(set(current_vals).difference(coord_ignore_previous[0]))
                else:
                    difference_vals = list(set(current_vals).difference(coord_ignore_previous))
                coord_ignore_previous = current_vals
                
                # add values to the ignore list according to which shells are necessary
                # if i in np.arange(self.grid.regular_grid_size+1):
                if i in _shells:
                    coord_ignore_list.append(difference_vals)
                    
            start_shell -= 1
            end_shell += 1
          
        return [j for i in coord_ignore_list for j in i]
        
    def get_modified_kernel(self, coord_ignore_list: list, kernel: np.ndarray) -> np.ndarray:
        
        coord_ignore_list = set(coord_ignore_list)
        final_kernel = []
        for i in range(len(kernel)):
            if kernel[i, 0] in coord_ignore_list or kernel[i, 1] in coord_ignore_list or kernel[i, 2] in coord_ignore_list:
            # if list(kernel[i, :3]) not in coord_ignore_list:
                pass
            else:
                final_kernel.append(kernel[i])
                
        return np.array(final_kernel)#.flatten()
    
    def generate_convolution_kernel(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Generate the convolution kernel (who interacts with who) for log grid convolutions
        Returns:
            (kernel offsets, kernel signs) | signs are used to determine when to take the complex conjugate (+1 = normal, -1 = conjugate)
        """
        if (
            self.cached_conv_kernel is not None
            and self.cached_conv_kernel["N"] == self.grid.N_points
            and self.cached_conv_kernel["l_params"] == self.grid.l_params
            and self.cached_conv_kernel["k0"].shape == self.grid.k0.shape
            and self.cached_conv_kernel["D"] == self.grid.D
        ):
            if (self.cached_conv_kernel["k0"] == self.grid.k0).all():
                return self.cached_conv_kernel["kernel"]
        
        if self.grid.l_params.get("dyadic"): # l = 2
            kernel_offsets = [(1, 0), (0, 1), (-1, -1)]
            kernel_signs = [(1, -1), (-1, 1), (1, 1)]
        
        if self.grid.l_params.get("a") and self.grid.l_params.get("b"):
            a, b = self.grid.l_params["a"], self.grid.l_params["b"]
            
            kernel_offsets = [(b, a), (a, b), (b - a, -a), (-a, b - a), (-b, a - b), (a - b, -b)]
            kernel_signs = [(1, -1), (-1, 1), (1, -1), (-1, 1), (1, 1), (1, 1)]
        
        if self.grid.l_params.get("plastic"):
            kernel_offsets = [
                (3, 1),
                (1, 3),
                (2, -1),
                (-1, 2),
                (-3, -2),
                (-2, -3),
                (5, 4),
                (4, 5),
                (1, -4),
                (-4, 1),
                (-5, -1),
                (-1, -5),
            ]

            kernel_signs = [
                (1, -1),
                (-1, 1),
                (1, -1),
                (-1, 1),
                (1, 1),
                (1, 1),
                (1, -1),
                (-1, 1),
                (1, -1),
                (-1, 1),
                (1, 1),
                (1, 1),
            ]

        # k=0
        i_list = list(range(-self.grid.ks[0].shape[0] + 1, self.grid.ks[0].shape[0]))
        i_list.remove(0)
        kernel_offsets_k0_ax0 = np.array([(0, 0)] + [(i, i) for i in i_list] * 2)
        kernel_signs_k0_ax0 = np.array(
            [(1, 1)] + [(1, -1) for _ in range((kernel_offsets_k0_ax0.shape[0] - 1) // 2)] + [(-1, 1) for _ in range((kernel_offsets_k0_ax0.shape[0] - 1) // 2)]
        )
        if self.grid.D > 1:
            i_list = list(range(-self.grid.ks[0].shape[1] + 1, self.grid.ks[0].shape[1]))
            i_list.remove(0)
            kernel_offsets_k0_ax1 = np.array([(0, 0)] + [(i, i) for i in i_list] * 2)
            kernel_signs_k0_ax1 = np.array(
                [(1, 1)]
                + [(1, -1) for _ in range((kernel_offsets_k0_ax1.shape[0] - 1) // 2)]
                + [(-1, 1) for _ in range((kernel_offsets_k0_ax1.shape[0] - 1) // 2)]
            )
        else:
            kernel_offsets_k0_ax1, kernel_signs_k0_ax1 = 1, 1
        if self.grid.k0.any(): # Removing this doesn't seem to remove all the k0 interactions. This needs to be done manually. 
            kernel_offsets += [(0, 0), (0, 0)]
            kernel_signs += [(1, 0), (0, 1)]
        # convert for Cython
        (
            kernel_offsets,
            kernel_signs,
            kernel_offsets_k0_ax0,
            kernel_signs_k0_ax0,
            kernel_offsets_k0_ax1,
            kernel_signs_k0_ax1,
        ) = (
            np.array(kernel_offsets, dtype=np.short),
            np.array(kernel_signs, dtype=np.short),
            np.array(kernel_offsets_k0_ax0, dtype=np.short),
            np.array(kernel_signs_k0_ax0, dtype=np.short),
            np.array(kernel_offsets_k0_ax1, dtype=np.short),
            np.array(kernel_signs_k0_ax1, dtype=np.short),
        )

        if self.grid.D == 1:
            # noinspection PyTypeChecker
            kernel = conv_kernel_generator.compute_interaction_kernel_1D(
                kernel_offsets,
                kernel_signs,
                kernel_offsets_k0_ax0,
                kernel_signs_k0_ax0,
                self.grid.k0,
                self.grid.ks[0].shape[0],
            )
        elif self.grid.D == 2:
            # noinspection PyTypeChecker
            kernel = conv_kernel_generator.compute_interaction_kernel_2D(
                kernel_offsets,
                kernel_signs,
                kernel_offsets_k0_ax0,
                kernel_signs_k0_ax0,
                kernel_offsets_k0_ax1,
                kernel_signs_k0_ax1,
                self.grid.k0[0],
                self.grid.k0[1],
                self.grid.ks[0].shape[0],
                self.grid.ks[0].shape[1],
            )
        elif self.grid.D == 3:
            # noinspection PyTypeChecker
            
            if self.grid.l_params.get("LES"):
                
                kernel = conv_kernel_generator.compute_interaction_kernel_3D(
                    kernel_offsets,
                    kernel_signs,
                    kernel_offsets_k0_ax0,
                    kernel_signs_k0_ax0,
                    kernel_offsets_k0_ax1,
                    kernel_signs_k0_ax1,
                    self.grid.k0[0],
                    self.grid.k0[1],
                    self.grid.k0[2],
                    self.grid.ks[0].shape[0]//2 + self.grid.k0.any(), # Do N x 2N x 2N
                    self.grid.ks[0].shape[1],
                    self.grid.ks[0].shape[2],
                )
                
                # Get the ignore list for the central part of the Grid. Interactions with the last shell are kept.
                coord_grid = self.generate_helper_grid_for_convolution('3D')
                coord_ignore_list = np.unique(coord_grid[self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES])
                # coord_ignore_list = np.unique(coord_grid[self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg])
                # print(np.sum(self.grid.ks[0] == 0))
                kx0_ignore_list = np.unique(coord_grid[self.grid.ks[0][self.grid.ks[0].shape[0]//2:, :, :] == 0])
                ky0_ignore_list = np.unique(coord_grid[self.grid.ks[1][self.grid.ks[0].shape[0]//2:, :, :] == 0])
                kz0_ignore_list = np.unique(coord_grid[self.grid.ks[2][self.grid.ks[0].shape[0]//2:, :, :] == 0])
                
                # import matplotlib.pyplot as plt
                # from mpl_toolkits.mplot3d import Axes3D
                
                # x = np.linspace(-1, 1, np.shape(self.grid.ks[0][self.grid.ks[0].shape[0]//2:, :, :])[0])
                # y = np.linspace(-1, 1, np.shape(self.grid.ks[0])[1])
                # z = np.linspace(-1, 1, np.shape(self.grid.ks[0])[2])
                
                # xx, yy, zz = np.meshgrid(x, y, z, indexing = 'ij')
                
                # coord_gridx = coord_grid + 1
                # coord_gridx[self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES] = 0
                
                # print(np.shape(coord_gridx))
                # coord_gridx[self.grid.ks[0][self.grid.ks[0].shape[0]//2:, :, :] == 0] = 0
                # coord_gridx[self.grid.ks[1][self.grid.ks[0].shape[0]//2:, :, :] == 0] = 0
                # coord_gridx[self.grid.ks[2][self.grid.ks[0].shape[0]//2:, :, :] == 0] = 0
                
                # ax1 = plt.figure().add_subplot(1, 1, 1, projection='3d')
                # # ax1.scatter(xx, yy, zz, c=np.ones(np.shape(coord_grid)))
                # ax1.scatter(xx, yy, zz, c=coord_gridx>0)
                # plt.show()
                
                # print(len(coord_grid[self.grid.ks[0] == 0]))
                # print(np.shape(self.grid.ks[0]))
                # print(np.shape(coord_grid))
                # print('Length of ignore list:', len(coord_ignore_list))
                # print('Length of k0 ignore list:', len(k0_ignore_list))
                # print(k0_ignore_list)
                # print(np.shape(kernel))
                # raise SystemError
                
                print('kernel length:', len(kernel))
                kernel = self.get_modified_kernel(coord_ignore_list, kernel)
                kernel = self.get_modified_kernel(kx0_ignore_list, kernel)
                kernel = self.get_modified_kernel(ky0_ignore_list, kernel)
                kernel = self.get_modified_kernel(kz0_ignore_list, kernel)
                print('modified kernel length:', len(kernel))
                kernel = kernel.flatten()
                # # raise SystemError
            
            # elif self.grid.l_params.get("PRLL"):
                
                # # Get the ignore list for shells corresponding to the log-lattice grid
                
                # coord_ignore_list = self.get_ignore_list_for_convolution('3D', np.arange(self.grid.regular_grid_size+1))
                # kernel = self.get_modified_kernel(coord_ignore_list, kernel)
                
            else:
                
                kernel = conv_kernel_generator.compute_interaction_kernel_3D(
                    kernel_offsets,
                    kernel_signs,
                    kernel_offsets_k0_ax0,
                    kernel_signs_k0_ax0,
                    kernel_offsets_k0_ax1,
                    kernel_signs_k0_ax1,
                    self.grid.k0[0],
                    self.grid.k0[1],
                    self.grid.k0[2],
                    self.grid.ks[0].shape[0],
                    self.grid.ks[0].shape[1],
                    self.grid.ks[0].shape[2],
                )
                print('regular kernel length:', len(kernel))
                kernel = kernel.flatten()
        else:
            raise ValueError
        # noinspection PyUnresolvedReferences
        logger.info(f"Convolution coeffs generated - approx {kernel.shape[0]} triads, kernel size approx {bytes2human(kernel.size * kernel.itemsize)}")
        Maths.cached_conv_kernel = {
            "N": self.grid.N_points,
            "l_params": self.grid.l_params,
            "D": self.grid.D,
            "k0": self.grid.k0,
            "kernel": kernel,
        }
        # noinspection PyTypeChecker
        return kernel

    # actual operations below
    @property
    def dx(self) -> np.ndarray:
        """x-derivative"""
        return 1j * self.grid.ks[0]

    @property
    def dy(self) -> np.ndarray:
        """y-derivative"""
        return 1j * self.grid.ks[1]

    @property
    def dz(self) -> np.ndarray:
        """z-derivative"""
        return 1j * self.grid.ks[2]
    
    @property
    def dx_r(self) -> np.ndarray:
        """x-derivative for regular part of the grid"""
        res = np.zeros_like(self.grid.ks[0], dtype = complex)
        res[self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES] = 1j*self.grid.ks[0, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES]
        return res

    @property
    def dy_r(self) -> np.ndarray:
        """y-derivative for regular part of the grid"""
        res = np.zeros_like(self.grid.ks[0], dtype = complex)
        res[self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES] = 1j*self.grid.ks[1, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES]
        return res

    @property
    def dz_r(self) -> np.ndarray:
        """z-derivative for regular part of the grid"""
        res = np.zeros_like(self.grid.ks[0], dtype = complex)
        res[self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES] = 1j*self.grid.ks[2, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES]
        return res
    
    @property
    def dx_ll(self) -> np.ndarray:
        """x-derivative for the log-lattice part of the grid"""
        ks = self.grid.ks
        ks[:, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES] = 0
        return 1j * ks[0]

    @property
    def dy_ll(self) -> np.ndarray:
        """y-derivative for the log-lattice part of the grid"""
        ks = self.grid.ks
        ks[:, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES] = 0
        return 1j * ks[1]

    @property
    def dz_ll(self) -> np.ndarray:
        """z-derivative for the log-lattice part of the grid"""
        ks = self.grid.ks
        ks[:, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES] = 0
        return 1j * ks[2]

    @property
    def d2x(self) -> np.ndarray:
        """2nd x-derivative"""
        return self.dx * self.dx

    @property
    def d2y(self) -> np.ndarray:
        """2nd y-derivative"""
        return self.dy * self.dy

    @property
    def d2z(self) -> np.ndarray:
        """2nd z-derivative"""
        return self.dz * self.dz

    # def extract_by_shell(self, f: np.ndarray, _type: str) -> np.ndarray:
        # """Zero out specific shells of the array. Used for PRRL.
        # NOTE: This is not correct as shell_pts doesn't seem to correctly mask out stuff. Remove the function if unnecessary.

        # Returns:
            # the partially zeroed out array
        # """
        
        # # shell_pts may not be correct for PRLL. Needs to be checked.
        
        # N = self.grid.regular_grid_size + self.grid.k0.any()
        # for i in range(N):
            # if not i in self.grid.overlappedPoints and not i == 0:
                # f[self.grid.shell_pts[i, 0]] = complex(0)
                
        # if _type == 'reg': # return the regular part of the array
            # N = self.grid.N_points
            # reg = self.grid.regular_grid_size
            # k0 = self.grid.k0.any()
            
            # f[:N-reg, :N-reg, :N-reg] = complex(0)
            # f[N+reg+k0:, N+reg+k0:, N+reg+k0:] = complex(0)
            
            # # return f[N-reg:N+reg+k0, N-reg:N+reg+k0, N-reg:N+reg+k0]
            # return f
        
        # else: # return the full log grid
            # return f
    
    def extract_by_shell(self, f: np.ndarray, whichShells: list) -> np.ndarray:
        """Extract specific shells of the array."""
        
        if whichShells[0] == 'reg': # Return the last shell of DNS
            
            tmp = np.zeros_like(f, dtype = complex)
            tmp[self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg] += f[self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg]
            tmp[self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES] = 0j
        
        elif whichShells[0] == 'LL': # Return first shell of LL
            
            tmp = np.zeros_like(f, dtype = complex)
            tmp[self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg] += f[self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg]
        
        elif whichShells[0] == 'LL_others': # return everything except the first shell
            
            tmp = np.zeros_like(f, dtype = complex)
            tmp += f
            tmp[self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg] = 0j
        
        else:
            
            raise NotImplementedError
        
        return tmp
        
    def padAndReturn(self, f:np.ndarray) -> np.ndarray:
        
        tmp = np.zeros_like(self.grid.ks[0], dtype = complex)
        # tmp[self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg] += f
        tmp[self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES] += f
        
        return tmp
        
    def convolve(self, f: np.ndarray, g: np.ndarray) -> np.ndarray:
        """Convolve the two arrays.

        Returns:
            the convolved array
        """
        
        with self.grid.time_tracker("convolution"):
            f_flat = f.flatten()
            res = np.zeros_like(f_flat)
            # noinspection PyUnresolvedReferences
            with self.grid.time_tracker("convolution_C"):
                # noinspection PyUnresolvedReferences
                self.convolve_c(self.convolution_kernel, self.convolution_kernel.size, f_flat, g.flatten(), res, len(res))
            res = res.reshape(f.shape)

        return res
        
    def convolve_with_kernel(self, f: np.ndarray, g: np.ndarray, convolution_kernel: np.ndarray) -> np.ndarray:
        """Convolve the two arrays with an explicitly defined kernel

        Returns:
            the convolved array
        """
        
        with self.grid.time_tracker("convolution"):
            f_flat = f.flatten()
            res = np.zeros_like(f_flat)
            # noinspection PyUnresolvedReferences
            with self.grid.time_tracker("convolution_C"):
                # noinspection PyUnresolvedReferences
                self.convolve_c(convolution_kernel, convolution_kernel.size, f_flat, g.flatten(), res, len(res))
            res = res.reshape(f.shape)

        return res
    
    def convolveLES_loggrid(self, f: np.ndarray, g: np.ndarray) -> np.ndarray:
        """Convolve the two arrays but only the logarithmic part of the grid.

        Returns:
            the convolved array
        """
        
        # Initialize the convolution kernel twice
        
        with self.grid.time_tracker("convolution"):
            f_flat = f.flatten()
            res = np.zeros_like(f_flat)
            # noinspection PyUnresolvedReferences
            with self.grid.time_tracker("convolution_C"):
                # noinspection PyUnresolvedReferences
                self.convolve_c(self.convolution_kernel, self.convolution_kernel.size, f_flat, g.flatten(), res, len(res))
            res = res.reshape(f.shape)

        return res
    
    def initializeForDNS(self, f: np.ndarray) -> np.ndarray:
        """
        Helper function to speed up DNS calculations
        """
        
        if not self.grid.l_params.get("PhaseShift"):
        
            return self.padAndIfft(f)
        
        else:
            
            return f
    
    def initializeForLES(self, f: np.ndarray) -> np.ndarray:
        """
        Helper function to speed up LES calculations
        """
        
        # return self.padAndIfft(f[self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg])
        if not self.grid.N_points == 1:
            # res = np.zeros_like(f, dtype = complex)
            # res[self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES] = f[self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES]
            # return res
            return self.padAndIfft(f[self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES])
        else:
            return f
        
    def padAndIfft(self, f: np.ndarray) -> np.ndarray:
        """
        Performs ifft and returns array in real space
        """
        K = 3 * np.array(f.shape) // 2
        if K[0]%2 == 0:
            # print('Ensure (2N+1) is odd as zero modes need to be at the center.')
            # raise SystemError 
            K += 1
        self.N_pad = np.array(f.shape)
        self.pad_actual = (K - self.N_pad)//2
        
        # f_real = np.zeros(K, dtype = complex)
        # print(f.shape)
        # print(K)
        # print(np.shape(f_real[self.pad_actual[0]: self.pad_actual[0] + self.N_pad[0], self.pad_actual[0]: self.pad_actual[0] + self.N_pad[0], self.pad_actual[0]: self.pad_actual[0] + self.N_pad[0]]))
        # print(self.pad_actual[0], self.pad_actual[0] + self.N_pad[0])
        # raise SystemError
    
        # Create large arrays and center the data
        f_real = np.zeros(K, dtype = complex)
        
        f_real[self.pad_actual[0]: self.pad_actual[0] + self.N_pad[0], 
           self.pad_actual[1]: self.pad_actual[1] + self.N_pad[1],
           self.pad_actual[2]: self.pad_actual[2] + self.N_pad[2]] = f
            
        # Scipy is consistently faster than Numpy, supports multithreading as well
        f_real = np.real(sp.fft.ifftn(sp.fft.ifftshift(f_real), norm = 'forward', workers = self.n_threads))
        # f_real = sp.fft.irfftn(sp.fft.ifftshift(f_real, axes = (1, 2)), norm = 'forward', s = (f_real.shape), axes = (1, 2, 0), workers = self.n_threads)
        
        return f_real
        
    def convolvePS(self, f: np.ndarray, g: np.ndarray) -> np.ndarray:
        """
        Similar to the convolution operation described above but in real space
        """
        
        # Use of 'forward' norm is unclear. Test first. Seems ok. The values look realistic. 
        # What about zero padding? This is also unclear.
        # Since I'm using 2N x 2N x 2N grid, one of the ifftshift and fftshift is not necessary.
        # Since the simulation keeps blowing up at the time of interaction of the vortices, dealiasing might be necessary. 
        
        # Use the 3/2 padding rule or 2/3 truncation rule for dealiasing. Yao and Hussain have used it. 
        
        # Size of the grid
        
        f_real = self.padAndIfft(f)
        g_real = self.padAndIfft(g)
            
        res = sp.fft.fftshift(sp.fft.fftn(f_real * g_real, norm = 'forward', workers = self.n_threads))
        
        # return cropped array
        return res[self.pad_actual[0]: self.pad_actual[0] + self.N_pad[0], self.pad_actual[1]: self.pad_actual[1] + self.N_pad[1], self.pad_actual[2]: self.pad_actual[2] + self.N_pad[2]]
    
    def convolvePS_semi(self, f: np.ndarray, g: np.ndarray) -> np.ndarray:
        """
        Similar to convolve PS but f is in real space already
        """
        
        # Use of 'forward' norm is unclear. Test first. Seems ok. The values look realistic. 
        # What about zero padding? This is also unclear.
        # Since I'm using 2N x 2N x 2N grid, one of the ifftshift and fftshift is not necessary.
        # Since the simulation keeps blowing up at the time of interaction of the vortices, dealiasing might be necessary. 
        
        # Use the 3/2 padding rule or 2/3 truncation rule for dealiasing. Yao and Hussain have used it. 
        
        # Size of the grid
        
        f_real = f
        g_real = self.padAndIfft(g)
        
        # print(np.shape(f_real), np.shape(g_real), np.shape(g))
        # raise SystemError
            
        res = sp.fft.fftshift(sp.fft.fftn(f_real * g_real, norm = 'forward', workers = self.n_threads))
        # res = sp.fft.fftshift(sp.fft.rfftn(f_real * g_real, axes=(1, 2, 0), norm='forward', workers = self.n_threads), axes=(1, 2))
        
        # return cropped array
        return res[self.pad_actual[0]: self.pad_actual[0] + self.N_pad[0], self.pad_actual[1]: self.pad_actual[1] + self.N_pad[1], self.pad_actual[2]: self.pad_actual[2] + self.N_pad[2]]
    
    def actConvolveScipyOld(self, f: np.ndarray, g: np.ndarray, nWorkers: int) -> np.ndarray:
        
        f_rs = np.real(sp.fft.ifftn(sp.fft.ifftshift(f), norm = 'forward', workers = nWorkers))
        g_rs = np.real(sp.fft.ifftn(sp.fft.ifftshift(g), norm = 'forward', workers = nWorkers))
        
        res = sp.fft.fftshift(sp.fft.fftn(f_rs * g_rs, norm = 'forward', workers = nWorkers))
        
        return res
    
    def actConvolveScipy(self, f: np.ndarray, g: np.ndarray, nWorkers: int) -> np.ndarray:
        
        f_rs = sp.fft.irfftn(sp.fft.ifftshift(f, axes = (1, 2)), norm = 'forward', s = (f.shape[1], f.shape[2], 2 * (f.shape[0] - 1) + self.grid.k0.any()), axes = (1, 2, 0), workers = self.n_threads)
        g_rs = sp.fft.irfftn(sp.fft.ifftshift(g, axes = (1, 2)), norm = 'forward', s = (g.shape[1], g.shape[2], 2 * (g.shape[0] - 1) + self.grid.k0.any()), axes = (1, 2, 0), workers = self.n_threads)

        res = sp.fft.fftshift(sp.fft.rfftn(f_rs * g_rs, axes=(1, 2, 0), norm='forward', workers = self.n_threads), axes=(1, 2))
        
        return res
    
    def convolvePhaseShiftIso(self, f: np.ndarray, g: np.ndarray) -> np.ndarray:
        """
        Similar to convolve PS_semi but for phase shifting
        """
        
        # f_real = f
        # g_real = np.real(sp.fft.ifftn(sp.fft.ifftshift(g), norm = 'forward', workers = self.n_threads))
        # print(np.shape(f), np.shape(g))
        # Shifted grid
        shiftVal = 1/(2*np.shape(f)[0]) # Shift by half a grid point. Box of size 1.
        
        res_shifted = np.zeros(f.shape, dtype = complex)
        
        kx, ky, kz = self.grid.ks
        
        for i in range(2):
            
            if i == 0:
                sx, sy, sz = 0, 0, 0
            else:
                sx, sy, sz = 1, 1, 1
        
            phaseShift = np.exp(1j*(kx*sx*shiftVal + ky*sy*shiftVal + kz*sz*shiftVal))
            res_shifted += (1/phaseShift) * self.actConvolveScipy(phaseShift * f, phaseShift * g, self.n_threads)
        
        res_shifted /= 2
        
        # print(np.allclose(res_shifted, self.convolvePS(f, g)))
        # print(np.max(res_shifted - self.convolvePS(f, g)))
        # raise SystemError
        
        return res_shifted
    
    def convolvePhaseShift(self, f: np.ndarray, g: np.ndarray) -> np.ndarray:
        """
        Similar to convolve PS_semi but for phase shifting
        """
        
        # f_real = f
        # g_real = np.real(sp.fft.ifftn(sp.fft.ifftshift(g), norm = 'forward', workers = self.n_threads))
        # print(np.shape(f), np.shape(g))
        # Shifted grid
        shiftVal = 1/(2*np.shape(f)[0]) # Shift by half a grid point. Box of size 1.
        
        res_shifted = np.zeros(f.shape, dtype = complex)
        
        kx, ky, kz = self.grid.ks
        
        for sx in (0, 1):
            for sy in (0, 1):
                for sz in (0, 1):
        
                    phaseShift = np.exp(1j*(kx*sx*shiftVal + ky*sy*shiftVal + kz*sz*shiftVal))
                    res_shifted += (1/phaseShift) * self.actConvolveScipy(phaseShift * f, phaseShift * g, self.n_threads)
        
        res_shifted /= 8
        
        # print(np.allclose(res_shifted, self.convolvePS(f, g)))
        # print(np.max(res_shifted - self.convolvePS(f, g)))
        # raise SystemError
        
        return res_shifted
        
    def convolvePRLL(self, f: np.ndarray, g: np.ndarray) -> np.ndarray:
        
        """
        Convolution for PRLL
        NOTE: This is implemented only for the dyadic case. Golden mean or other lattice spacings require different handling.
        Regular grid is done with pseudo-spectral scheme i.e., convolvePS
        Log grid is done twice - once with the length of the regular grid and once with the full grid
        Convolution = Convolution_regular - Convolution_log_overlapped_part + Convolution_log_full_log_grid
        """
        
        if self.grid.l_params.get("dyadic"):
        
            # Convolution = Convolution_regular_grid - Convolution_log_overlapped_part + Convolution_log_full_log_grid
            
            # Regular part - pseudo spectral method
            N = self.grid.N_points
            reg = self.grid.regular_grid_size
            k0 = self.grid.k0.any()
            convolution_regular = self.convolvePS(f[N-reg:N+reg+k0, N-reg:N+reg+k0, N-reg:N+reg+k0], g[N-reg:N+reg+k0, N-reg:N+reg+k0, N-reg:N+reg+k0])
            
            # Testing - from what I can see, there is no issue with convolution_regular
            
            # print(np.shape(convolution_regular))
            # print(np.shape(f))
            # print(N-reg, N+reg+k0)
            # print(N, reg, k0)
            # raise SystemError
            
            # Ok, for the log-grid, this seems a bit problematic. If I wanted to use a 
            # separate log-grid, the number of grid points from the PRRL grid to the log-grid won't
            # match for a particular shell. For instance, n = 4 is the fourth shell on a regular grid
            # but the third shell on the log-grid. 
            # One easy way to bypass this is to use the PRRL grid as is and use shell_pts to zero out the values. 
            # Not sure if there is any other way. Will keep thinking. Otherwise, this is computationally expensive especially
            # larger regular grids. 
            
            # Log grid - overlapped part
            # In the first run, this threw a seg fault. Be cautious.
            # Subsequent attempts seem to have no problems. Weird. 
            # Seg fault may be related to n workers? No. Something else.
            # The length of the array could be the issue. This seems to work
            
            f_log_overlap = self.extract_by_shell(f, 'reg')
            g_log_overlap = self.extract_by_shell(g, 'reg')
            convolution_log_overlap = self.convolve(f_log_overlap, g_log_overlap)
            
            # Force the zero'd out parts to be zero. This has no impact on the spectrum.
            convolution_log_overlap = self.extract_by_shell(convolution_log_overlap, 'reg')
            convolution_log_overlap = convolution_log_overlap[N-reg:N+reg+k0, N-reg:N+reg+k0, N-reg:N+reg+k0]
            
            # print(convolution_log_overlap)
            # print(np.shape(convolution_log_overlap))
            # raise SystemError
            
            # Log grid - full grid
            
            f_log_full = self.extract_by_shell(f, 'full')
            g_log_full = self.extract_by_shell(g, 'full')
            convolution_log_full = self.convolve(f_log_full, g_log_full)
            
            # Force the zero'd out parts to be zero. This has no impact on the spectrum.
            convolution_log_full = self.extract_by_shell(convolution_log_full, 'full')
            
            # Testing - This seems to work fine too. 
            
            # print(np.shape(convolution_log_full))
            # raise SystemError
            
            # Calculate full convolution
            res = convolution_log_full
            res_regular = convolution_regular - convolution_log_overlap
            res[N-reg:N+reg+k0, N-reg:N+reg+k0, N-reg:N+reg+k0] += res_regular
            
            # There seems to be a loss of energy after the first TS. Need to check.
            # Check if there's any issue with the regular part of the grid. This seems alright.
            
            # res = np.zeros_like(f, dtype = complex)
            # res[N-reg:N+reg+k0, N-reg:N+reg+k0, N-reg:N+reg+k0] = convolution_regular
            
            # Add log contributions from the full grid
            # This already has some issues
            # res = convolution_log_full 
            # res[N-reg:N+reg+k0, N-reg:N+reg+k0, N-reg:N+reg+k0] += convolution_regular
            
            # Subtract log contributions from the regular grid
            # This has issues too
            # res = np.zeros_like(f, dtype = complex)
            # res[N-reg:N+reg+k0, N-reg:N+reg+k0, N-reg:N+reg+k0] = convolution_regular - convolution_log_overlap
            
            # Attempt log-calculations only with the last shell
            # This is bad. Don't do this.
            # f_log_LESlike = f
            # g_log_LESlike = g
            # f_log_LESlike[N-reg+1:N+reg+k0-1, N-reg+1:N+reg+k0-1, N-reg+1:N+reg+k0-1] = complex(0)
            # g_log_LESlike[N-reg+1:N+reg+k0-1, N-reg+1:N+reg+k0-1, N-reg+1:N+reg+k0-1] = complex(0)
            # convolution_log_LESlike = self.convolve(f_log_LESlike, g_log_LESlike)
            
            # res = np.zeros_like(f, dtype = complex)
            # res[N-reg:N+reg+k0, N-reg:N+reg+k0, N-reg:N+reg+k0] = convolution_regular
            # res += convolution_log_LESlike
            
            # print(np.shape(res))
            
            # raise SystemError
            
            # print('Worked')
            
            # Now extract the log grid from the PRLL grid
            # print(self.grid.ks_1D/self.grid.k_min)
            # print(self.grid.ks_1D)
            # print(self.grid.shell_pts[:, 1])
            # print(len(np.where(self.grid.shell_pts[1, 0] == 1)[0]))
            # for i in range(10):
                # print(len(self.grid.ks_modulus[self.grid.ks_modulus == self.grid.ks_1D[i]]))
            # raise SystemError
        
        elif self.grid.l_params.get("plastic") or (self.grid.l_params.get("a") and self.grid.l_params.get("b")):
            
            raise NotImplementedError
        
        return res
    
    def convolveLES_regular(self, f: np.ndarray, g: np.ndarray) -> np.ndarray:
        
        """
        Convolution for LES
        """
        
        # Use pseudo spectral method for the regular part of the grid
        
        # return self.convolvePS_semi(f, g[self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg])
        # if not self.grid.N_points == 1:
            # return self.convolvePS(f, g)
        # else:
        # return self.convolvePS(f, g)
        return self.convolvePS_semi(f, g[self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES])
    
    def convolveLES_loggrid(self, f: np.ndarray, g: np.ndarray) -> np.ndarray:
        
        """
        Convolution for LES. Use N x 2N x 2N like a regular log-lattice simulation
        
        returns: padded out array matching 2N x 2N x 2N
        """
        
        N = self.grid.N_points
        
        res = np.zeros_like(f, dtype = complex)
        tmp = self.convolve(f[N:, :, :], g[N:, :, :])
        res[N:, :, :] += tmp
        
        # print(np.sum(res))
        # raise SystemError
        
        return res
    
    def convolveLES(self, f: np.ndarray, g: np.ndarray) -> np.ndarray:
        
        """
        Convolution for LES
        """
        
        # Use pseudo spectral method for the regular part of the grid only if regular != 0
        
        if not self.l_params.get("regular") == 0:
        
            # convolution_regular = self.convolvePS(f[self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg], g[self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg])
            convolution_regular = self.convolvePS(f[self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES], g[self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES])
        
        # Test if there are any issues with the regular part of the grid - works fine
        
        # res = np.zeros_like(f, dtype = complex)
        # res[N-reg:N+reg+k0, N-reg:N+reg+k0, N-reg:N+reg+k0] = convolution_regular
        
        # Compute the log-lattice contributions by blanking out the regular part of the grid
        
        print(np.shape(f))
        raise SystemError
        
        convolution_log = self.convolve(f, g)
        
        # print(np.sum(convolution_log[start_LES:end_LES, start_LES:end_LES, start_LES:end_LES])) # This is now correct
        # print(np.sum(convolution_log)) # This is now correct
        
        # Test if there are any issues with the log part of the grid - seems to work.
        
        # res = convolution_log
        # res[self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg] += convolution_regular
        
        # res = np.zeros_like(f, dtype = complex)
        # res_alt = np.zeros_like(f, dtype = complex)
        
        # Add the convolution from the regular part of the grid
        # res[self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg] += convolution_regular
        # # Subtract the convolution at the last regular shell with the first log shell
        # res[self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg] -= convolution_log[self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg]
        # # Add log-contribution from the rest of the grid
        # res_alt += convolution_log
        # res_alt[self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg] = 0j
        # res += res_alt
        
        # This blows up.
        # res_full = np.zeros_like(f, dtype = complex)
        # res += convolution_log
        # res_alt[self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg] += convolution_regular
        # res_alt[self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES] = 0j
        # res -= res_alt
        # res_full[self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg, self.grid.start_reg:self.grid.end_reg] += convolution_regular
        # res[self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES] += res_full[self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES]
        
        return convolution_regular, convolution_log
    
    def _convolve_batch_V_inner(self, fgs: list[tuple[np.ndarray, np.ndarray]], V: int) -> np.ndarray:
        """Inner function for <_convolve_batch_V>. Convolves in batch V couples, calling the corresponding ``convolve_list_batch_V`` function in C."""
        if V == 1:
            f, g = fgs[0][0], fgs[0][1]
            f_flat = f.flatten()
            res = np.zeros_like(f_flat)
            with self.grid.time_tracker("convolution_C"):
                # noinspection PyUnresolvedReferences
                self.convolve_c(self.convolution_kernel, self.convolution_kernel.size, f_flat, g.flatten(), res, len(res))
            return res
        fsize = fgs[0][0].size
        N_batch = len(fgs)
        res = np.zeros((fsize * N_batch,), dtype=fgs[0][0].dtype)

        f_flats, g_flats = [], []
        for f, g in fgs:
            f_flats.append(f.flatten())
            g_flats.append(g.flatten())

        arr_f, arr_g = (ct.c_void_p * N_batch)(), (ct.c_void_p * N_batch)()  # create array of pointers
        for i in range(N_batch):
            arr_f[i], arr_g[i] = f_flats[i].ctypes.data_as(ct.c_void_p), g_flats[i].ctypes.data_as(ct.c_void_p)

        with self.grid.time_tracker("convolution_C"):
            # noinspection PyUnresolvedReferences
            self.convolve_c_batch_V[V](self.convolution_kernel, self.convolution_kernel.size, arr_f, arr_g, fsize, N_batch, res)

        return res

    def _convolve_batch_V(self, fgs: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        """from couples ``((f0, g0), (f1, g1), ...)``, computes their convolution

        Returns:
            the convolved arrays ``f0*g0``, ``f1*g1``, etc.
        """
        with self.grid.time_tracker("convolution"):
            max_V = 4  # relevant for most processors. This is not threading ! This is how many convolutions we compute "at the same time" on one thread.
            N_batch = len(fgs)
            N_V, diff_V = N_batch // max_V, N_batch % max_V
            res_maxV, res_diffV = np.array([], dtype=fgs[0][0].dtype), np.array([], dtype=fgs[0][0].dtype)
            if N_V > 0:
                res_maxV = self._convolve_batch_V_inner(fgs[: N_V * max_V], max_V)
            if diff_V > 0:
                res_diffV = self._convolve_batch_V_inner(fgs[-diff_V:], diff_V)

            res = np.concatenate((res_maxV, res_diffV)).reshape((len(fgs),) + fgs[0][0].shape)
        return res

    def _convolve_batch_list_slower(self, fgs: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        """from couples ``((f0, g0), (f1, g1), ...)``, computes their convolution using batched OMP-supported convolutions

        Returns:
            the convolved arrays ``f0*g0``, ``f1*g1``, etc.
        """
        with self.grid.time_tracker("convolution"):
            fsize = fgs[0][0].size
            N_batch = len(fgs)
            res = np.zeros((fsize * N_batch,), dtype=fgs[0][0].dtype)

            f_flats, g_flats = [], []
            for f, g in fgs:
                f_flats.append(f.flatten())
                g_flats.append(g.flatten())

            arr_f, arr_g = (ct.c_void_p * N_batch)(), (ct.c_void_p * N_batch)()  # create array of pointers
            for i in range(N_batch):
                arr_f[i], arr_g[i] = f_flats[i].ctypes.data_as(ct.c_void_p), g_flats[i].ctypes.data_as(ct.c_void_p)

            with self.grid.time_tracker("convolution_C"):
                # noinspection PyUnresolvedReferences
                convolver_c.convolve_list_omp(self.convolution_kernel, self.convolution_kernel.size, arr_f, arr_g, fsize, N_batch, res)

            res = res.reshape((len(fgs),) + fgs[0][0].shape)
        return res

    def _convolve_batch_list(self, fgs: list[tuple[np.ndarray, np.ndarray]]) -> Iterable[np.ndarray]:
        """from couples ``((f0, g0), (f1, g1), ...)``, computes their convolution

        Returns:
            the convolved arrays ``f0*g0``, ``f1*g1``, etc.
        """
        # for (f, g) in fgs:
            # print(np.sum(self.convolve(f, g)))
            # raise SystemError
        return [self.convolve(f, g) for (f, g) in fgs]
    
    def _convolve_batch_pseudo_spectral(self, fgs: list[tuple[np.ndarray, np.ndarray]]) -> Iterable[np.ndarray]:
        """from couples ``((f0, g0), (f1, g1), ...)``, computes their convolution

        Returns:
            the convolved arrays ``f0*g0``, ``f1*g1``, etc.
        """
        return [self.convolvePS(f, g) for (f, g) in fgs]
    
    def semi_convolve_batch_pseudo_spectral(self, fgs: list[tuple[np.ndarray, np.ndarray]]) -> Iterable[np.ndarray]:
        """from couples ``((f0, g0), (f1, g1), ...)``, computes their convolution

        Returns:
            the convolved arrays ``f0*g0``, ``f1*g1``, etc.
        """
        if not self.grid.l_params.get("PhaseShift") and not self.grid.l_params.get("PhaseShiftIso"):
        
            return [self.convolvePS_semi(f, g) for (f, g) in fgs]
        
        elif self.grid.l_params.get("PhaseShift") :
            
            return [self.convolvePhaseShift(f, g) for (f, g) in fgs]
            
        else:
            
            return [self.convolvePhaseShiftIso(f, g) for (f, g) in fgs]
        
    def _convolve_batch_PRLL(self, fgs: list[tuple[np.ndarray, np.ndarray]]) -> Iterable[np.ndarray]:
        """from couples ``((f0, g0), (f1, g1), ...)``, computes their convolution

        Returns:
            the convolved arrays ``f0*g0``, ``f1*g1``, etc.
        """
        return [self.convolvePRLL(f, g) for (f, g) in fgs]
    
    def _convolve_batch_LES_regular(self, fgs: list[tuple[np.ndarray, np.ndarray]]) -> Iterable[np.ndarray]:
        """from couples ``((f0, g0), (f1, g1), ...)``, computes their convolution

        Returns:
            the convolved arrays ``f0*g0``, ``f1*g1``, etc.
        """
        return [self.convolveLES_regular(f, g) for (f, g) in fgs]
    
    def _convolve_batch_LES_loggrid(self, fgs: list[tuple[np.ndarray, np.ndarray]]) -> Iterable[np.ndarray]:
        """from couples ``((f0, g0), (f1, g1), ...)``, computes their convolution

        Returns:
            the convolved arrays ``f0*g0``, ``f1*g1``, etc.
        """
        return [self.convolveLES_loggrid(f, g) for (f, g) in fgs]
    
    def _convolve_batch_LES(self, fgs: list[tuple[np.ndarray, np.ndarray]]) -> Iterable[np.ndarray]:
        """from couples ``((f0, g0), (f1, g1), ...)``, computes their convolution

        Returns:
            the convolved arrays ``f0*g0``, ``f1*g1``, etc.
        """
        return [self.convolveLES(f, g) for (f, g) in fgs]

    @staticmethod
    def cross2D(a: ArrayLike, b: ArrayLike) -> np.ndarray:
        """2D cross product of tangent vector (a) and tangent vector (b) -> normal vector"""
        ax, ay = np.array(a)
        bx, by = np.array(b)
        return ax * by - ay * bx

    @staticmethod
    def cross2Dt(a: ArrayLike, b: ArrayLike) -> np.ndarray:
        """2D cross product of tangent vector (a) and normal vector (b) -> tangent vector"""
        ax, ay = np.array(a)
        return np.array([ay * b, -ax * b])

    @staticmethod
    def cross3D(a: ArrayLike, b: ArrayLike) -> np.ndarray:
        """3D cross product"""
        ax, ay, az = np.array(a)
        bx, by, bz = b
        return np.array([ay * bz - az * by, bx * az - bz * ax, ax * by - ay * bx])

    def rot2D(self, a: ArrayLike) -> np.ndarray:
        """2D rotational of tangent vector -> normal vector"""
        return 1j * self.cross2D(self.grid.ks, a)

    def rot2Dt(self, a: ArrayLike) -> np.ndarray:
        """2D rotational of normal vector (a) -> tangent vector"""
        return 1j * self.cross2Dt(self.grid.ks, a)

    def rot3D(self, a: ArrayLike) -> np.ndarray:
        """3D rotational"""
        return 1j * self.cross3D(self.grid.ks, a)
    
    def rot3D_reg(self, a: ArrayLike) -> np.ndarray:
        """3D rotational"""
        ks = self.grid.ks[:, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES]
        return 1j * self.cross3D(ks, a)

    def rot2Dt_inv(self, a: ArrayLike) -> np.ndarray:
        """Inverse rotational for 2D fields, *assuming div = 0*"""
        return -self.laplacian_inv * self.rot2D(a)

    def rot2D_inv(self, a: ArrayLike) -> np.ndarray:
        """Inverse rotational for 2D fields"""
        return -self.laplacian_inv * self.rot2Dt(a)

    def rot3D_inv(self, a: ArrayLike) -> np.ndarray:
        """Inverse rotational for 3D fields, *assuming div = 0*"""
        return -self.laplacian_inv * self.rot3D(a)
    
    def rot3D_inv_reg(self, a: ArrayLike) -> np.ndarray:
        """Inverse rotational for 3D fields, *assuming div = 0*"""
        a = np.array(a)
        res = np.zeros_like(self.grid.ks, dtype = complex)
        res[:, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES] = self.rot3D_reg(a[:, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES])
        return -self.laplacian_inv_reg * res

    @property
    def laplacian(self) -> np.ndarray:
        """laplacian"""
        return -self.grid.ks_modulus**2
    
    @property
    def laplacian_reg(self) -> np.ndarray:
        """laplacian for the regular part of the grid"""
        if not self.grid.N_points == 1:
            ks = self.grid.ks[:, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES]
            ks_modulus = np.linalg.norm(ks, axis=0)
            res = np.zeros_like(self.grid.ks_modulus, dtype = complex)
            res[self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES] = -ks_modulus**2

            return res
        else:
            return self.laplacian

    @staticmethod
    def inv(f: ArrayLike) -> np.ndarray:
        """Inverse of a linear operator.

        it's assumed that where the operator is zero, the function to invert will also be zero
        """
        f = np.array(f)
        nz = f != 0
        f[nz] = 1 / f[nz]
        return f

    @property
    def laplacian_inv(self) -> np.ndarray:
        """inverse laplacian"""
        return self.inv(self.laplacian)
    
    @property
    def laplacian_inv_reg(self) -> np.ndarray:
        """inverse laplacian"""
        return self.inv(self.laplacian_reg)

    def div3D(self, a: ArrayLike) -> np.ndarray:
        """3D divergence"""
        ax, ay, az = a
        return self.dx * ax + self.dy * ay + self.dz * az

    def div2D(self, a: ArrayLike) -> np.ndarray:
        """2D divergence"""
        ax, ay = a
        return self.dx * ax + self.dy * ay

    def inner_product(self, f: ArrayLike, g: ArrayLike) -> float:
        """Log grid inner product"""
        mask = np.ones_like(g)
        f = np.array(f)
        if self.grid.k0[0]:
            if len(f.shape) == len(self.grid.ks[0].shape) + 1:  # vector field
                mask[:, self.grid.ks[0] == 0] = 1 / 2
            else:  # scalar field
                mask[self.grid.ks[0] == 0] = 1 / 2
        return 2 * np.sum(f * np.conj(g * mask)).real

    def self_inner_product(self, f: ArrayLike) -> float:
        """inner product applied on oneself"""
        return self.inner_product(f, f)  # noqa
    
    def inner_product_reg(self, f: ArrayLike, g: ArrayLike) -> float:
        """Log grid inner product"""
        mask = np.ones_like(g)
        f = np.array(f)
        ks = self.grid.ks[:, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES]
        if self.grid.k0[0]:
            if len(f.shape) == len(ks[0].shape) + 1:  # vector field
                mask[:, ks[0] == 0] = 1 / 2
            else:  # scalar field
                mask[ks[0] == 0] = 1 / 2
        return 2 * np.sum(f * np.conj(g * mask)).real

    def self_inner_product_reg(self, f: ArrayLike) -> float:
        """inner product applied on oneself"""
        return self.inner_product_reg(f, f)  # noqa

    def P_projector(self, A: ArrayLike) -> np.ndarray:
        """Projects vector field to divergenceless field (transverse field in Fourier)

        Args:
            A: initial D dimensional field

        Returns:
            A': divergenceless/transverse field
        """
        ks, ks_modulus = self.grid.ks, self.grid.ks_modulus
        Calc = np.zeros_like(A, dtype="complex")
        if len(Calc.shape) == len(self.grid.ks[0].shape) + 1:
            Calc[:, self.grid.k_nonzero] = (ks * np.sum(A * ks, axis=0))[:, self.grid.k_nonzero] / ks_modulus[self.grid.k_nonzero] ** 2
        else:
            Calc[self.grid.k_nonzero] = (ks * np.sum(A * ks, axis=0))[self.grid.k_nonzero] / ks_modulus[self.grid.k_nonzero] ** 2

        return A - Calc
    
    def P_projector_reg(self, A: ArrayLike) -> np.ndarray:
        """Similar to above. Meant for regular-grid of LES.

        Args:
            A: initial D dimensional field

        Returns:
            A': divergenceless/transverse field
        """
        
        if not self.grid.N_points == 1:
        
            ks = self.grid.ks[:, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES]
            ks_modulus = np.linalg.norm(ks, axis=0)
            k_nonzero = ks_modulus > 0
            
            A = np.array(A)
            A = A[:, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES]
            
            Calc = np.zeros_like(A, dtype="complex")
            if len(Calc.shape) == len(ks[0].shape) + 1:
                Calc[:, k_nonzero] = (ks * np.sum(A * ks, axis=0))[:, k_nonzero] / ks_modulus[k_nonzero] ** 2
            else:
                Calc[k_nonzero] = (ks * np.sum(A * ks, axis=0))[k_nonzero] / ks_modulus[k_nonzero] ** 2

            # Pad with zeros before returning
            res = np.zeros_like(self.grid.ks, dtype = complex)
            res[:, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES] = A - Calc

            return res
        
        else:
            
            return self.P_projector(A)
    
    def P_projector_LL(self, A: ArrayLike) -> np.ndarray:
        """Similar to above. Meant for log-grid of LES.

        Args:
            A: initial D dimensional field

        Returns:
            A': divergenceless/transverse field
        """
        
        # print(np.shape(self.grid.ks))
        # print(np.shape(A))
        ks = self.grid.ks
        # ks = self.grid.ks[:, self.grid.N_points:, :, :]
        ks[:, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES] = 0
        A = np.array(A)
        A[:, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES] = 0
        ks_modulus = np.linalg.norm(ks, axis=0)
        k_nonzero = ks_modulus > 0
        # print(np.shape(ks))
        # raise SystemError
        
        # ks, ks_modulus = self.grid.ks, self.grid.ks_modulus
        Calc = np.zeros_like(A, dtype="complex")
        if len(Calc.shape) == len(ks[0].shape) + 1:
            Calc[:, k_nonzero] = (ks * np.sum(A * ks, axis=0))[:, k_nonzero] / ks_modulus[k_nonzero] ** 2
        else:
            Calc[k_nonzero] = (ks * np.sum(A * ks, axis=0))[k_nonzero] / ks_modulus[k_nonzero] ** 2
            
        # Pad with zeros before returning
        # res = np.zeros_like(self.grid.ks)
        # res[:, self.grid.N_points:, :, :] = A - Calc

        return A - Calc

    def enforce_grid_symmetry_arr(self, arr: ArrayLike) -> np.ndarray:
        """Force the ``f(-k)=f(k).conj`` symmetries along ``k=0`` axes. Modifies the array in-place"""
        arr = np.array(arr)
        grid = self.grid
        D = grid.D
        arr[grid.ks_modulus == 0] = arr[grid.ks_modulus == 0].real  # enfore symmetry
        if D > 1:
            arr[(grid.ks[0] == 0) & (grid.ks[1] < 0)] = arr[(grid.ks[0] == 0) & (grid.ks[1] > 0)][::-1].conjugate()
        if D > 2:
            arr[(grid.ks[0] == 0) & (grid.ks[1] == 0) & (grid.ks[2] < 0)] = arr[(grid.ks[0] == 0) & (grid.ks[1] == 0) & (grid.ks[2] > 0)][::-1].conjugate()

        return arr

    def enforce_boundary_symmetry_arr(self, arr: ArrayLike, sgn: complex) -> np.ndarray:
        """Force the f(-k_D) = sgn * f(k_D) symmetries. Modifies the array in-place"""
        arr = np.array(arr)
        if self.grid.D == 1:
            arr = (arr + sgn * arr.conj()) / 2
        else:
            arr = (arr + sgn * np.flip(arr, axis=-1)) / 2
        return arr

    def enforce_grid_symmetry_dict(self, fields: dict) -> dict:
        """forces symmetry for all fields of dict, in-place"""
        if self.grid.k0[0]:  # only enforce if we have k0 mode to avoid slowing down
            for field_name, field in fields.items():
                fields[field_name] = self.enforce_grid_symmetry_arr(field)

        return fields

    def enforce_boundary_symmetry_dict(self, fields: dict) -> dict:
        """forces symmetry for all fields of dict, in-place"""
        if self.grid.parities != {}:
            for field_name, field in fields.items():
                fields[field_name] = self.enforce_boundary_symmetry_arr(field, self.grid.parities[field_name])
        return fields


class Physics:
    """Computes a few classical physical properties"""

    def __init__(self, grid: "Grid"):
        self.grid = grid
    
    def vorticity_components(self) -> float:
        w1, w2, w3 = self.grid.maths.rot3D([ux, uy, uz])
        return w1, w2, w3

    def enstrophy(self) -> float:
        """enstrophy Ω=ω²/2"""
        if self.grid.D == 3:
            if "wx" in self.grid.fields:
                wx = self.grid.fields["wx"]
                wy = self.grid.fields["wy"]
                wz = self.grid.fields["wz"]
                w = [wx, wy, wz]
            else:
                ux = self.grid.fields["ux"]
                uy = self.grid.fields["uy"]
                uz = self.grid.fields["uz"]
                w = self.grid.maths.rot3D([ux, uy, uz])
            Omegax = self.grid.maths.self_inner_product(w[0]) / 2
            Omegay = self.grid.maths.self_inner_product(w[1]) / 2
            Omegaz = self.grid.maths.self_inner_product(w[2]) / 2
            Omega = self.grid.maths.self_inner_product(w) / 2
            return Omegax.real, Omegay.real, Omegaz.real, Omega.real

        if self.grid.D == 2:
            if "w" in self.grid.fields:
                w = self.grid.fields["w"]
            else:
                ux = self.grid.fields["ux"]
                uy = self.grid.fields["uy"]
                w = self.grid.maths.rot2D([ux, uy])
            Omega = self.grid.maths.self_inner_product(w) / 2
            return Omega.real

        else:
            raise NotImplementedError("1D isn't coded yet")

    def energy(self) -> float:
        """kinetic energy E=u²/2"""
        match self.grid.D:
            case 3:
                u = self.grid.maths.rot3D_inv(self.grid.field("wx", "wy", "wz")) if "wx" in self.grid.fields else self.grid.field("ux", "uy", "uz")
                # print(np.shape(u))
                # print(self.grid.start_LES, self.grid.end_LES)
                # u = np.array(u)
                # u = u[:, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES, self.grid.start_LES:self.grid.end_LES]
            case 2:
                if "w" in self.grid.fields:
                    w = self.grid.fields["w"]
                    u = self.grid.maths.rot2D_inv(w)
                elif "psi" in self.grid.fields:
                    psi = self.grid.fields["psi"]
                    u = self.grid.maths.rot2Dt(psi)
                else:
                    ux = self.grid.fields["ux"]
                    uy = self.grid.fields["uy"]
                    u = [ux, uy]
            case 1:
                u = self.grid.fields["u"]
            case _:
                raise ValueError

        E = self.grid.maths.self_inner_product(u) / 2
        # E = self.grid.maths.self_inner_product_reg(u) / 2
        return E.real

    def helicity(self) -> complex:
        """helicity H=u*ω"""
        if self.grid.D != 3:
            raise NotImplementedError("1D/2D isn't coded yet")

        wx = self.grid.fields["wx"]
        wy = self.grid.fields["wy"]
        wz = self.grid.fields["wz"]
        w = np.array([wx, wy, wz])

        u = self.grid.maths.rot3D_inv(w)
        H = self.grid.maths.inner_product(u, w)
        return H.real

    def spectrum(self, fun: Callable[[dict[str, np.ndarray], np.ndarray], np.ndarray], normalize: bool = True) -> np.ndarray:
        """Spectrum for the quantity calculated by the callback
        Callback takes two args: ``fields`` and ``ks``. The first one is ``grid.fields``. The second one is a grid-shaped bool array corresponding to concerned ``ks``.
        The callback should return a summable np.ndarray ``[observable(k) for k in ks]``.
        Ex kinetic energy 2D: ``fun(fields, ks) = ux[k]*conj(ux[k]) + uy[k]*conj(uy[k])``

        Returns:
            np.ndarray of the spectrum along each point of
            grid.ks_1D
        TODO update utest
        """
        return self.compute_by_shell(fun, normalize=normalize)
    
    def spectrum2(self, field: np.ndarray, normalize: bool = True) -> np.ndarray:
        """Spectrum for the quantity calculated by the callback
        Callback takes two args: ``fields`` and ``ks``. The first one is ``grid.fields``. The second one is a grid-shaped bool array corresponding to concerned ``ks``.
        The callback should return a summable np.ndarray ``[observable(k) for k in ks]``.
        Ex kinetic energy 2D: ``fun(fields, ks) = ux[k]*conj(ux[k]) + uy[k]*conj(uy[k])``

        Returns:
            np.ndarray of the spectrum along each point of
            grid.ks_1D
        TODO update utest
        """
        return self.compute_by_shell2(field, normalize=normalize)
    
    def cumulative_k(self, fun: Callable[[dict[str, np.ndarray], np.ndarray], np.ndarray]) -> np.ndarray:
        """Compute the cumulative quantity between wave number 0 and k, defined by the sum over \\|k'| < k of that quantity
        TODO add utest
        """
        return np.cumsum(self.compute_by_shell(fun))

    def compute_by_shell(self, fun: Callable[[dict[str, np.ndarray], np.ndarray], np.ndarray], normalize: bool = True) -> np.ndarray:
        """Structure function for the quantity calculated by the callback
        Callback takes two args: fields and ks. The first one is grid.fields. The second one is a grid-shaped bool array corresponding to concerned ks.
        The callback should return a summable np.ndarray [observable(k) for k in ks].
        Ex kinetic energy 2D: fun(fields, ks) = ux[k]*conj(ux[k]) + uy[k]*conj(uy[k])

        Args:
            fun: the function to compute
            normalize: if True, normalize the result on each shell

        Returns:
            np.ndarray of the structure function along each point of
            grid.ks_1D
        TODO: add utest
        """
        grid = self.grid
        result_by_shell = np.zeros((grid.N_points + (1 if grid.k0.any() else 0),))

        for i, k in enumerate(grid.ks_1D):
            # print(i, grid.shell_pts[i][1])
            pts, N_k = grid.shell_pts[i]
            if N_k == 0:
                continue
            res = np.sum(fun(grid.fields, pts))
            if normalize:
                if not self.grid.l_params.get("DNS"):
                    res /= (grid.l - 1) * k * N_k if k != 0 else 1
                else:
                    res /= k * N_k if k != 0 else 1 # Check if this is correct
            assert res.imag == 0, "compute_by_shell: got imaginary results"
            result_by_shell[i] += res
            
            # print('asdasd', i, res)

        return result_by_shell

    def cumulative_k2(self, field: np.ndarray) -> np.ndarray:
        """Compute the cumulative quantity between wave number 0 and k, defined by the sum over \\|k'| < k of that quantity
        TODO add utest
        """
        return np.cumsum(self.compute_by_shell2(field))

    def compute_by_shell2(self,  field: np.ndarray, normalize: bool = True) -> np.ndarray:
        """Structure function for the quantity calculated by the callback
        Callback takes two args: fields and ks. The first one is grid.fields. The second one is a grid-shaped bool array corresponding to concerned ks.
        The callback should return a summable np.ndarray [observable(k) for k in ks].
        Ex kinetic energy 2D: fun(fields, ks) = ux[k]*conj(ux[k]) + uy[k]*conj(uy[k])

        Args:
            fun: the function to compute
            normalize: if True, normalize the result on each shell

        Returns:
            np.ndarray of the structure function along each point of
            grid.ks_1D
        TODO: add utest
        """
        grid = self.grid
        result_by_shell = np.zeros((grid.N_points + (1 if grid.k0.any() else 0),))

        for i, k in enumerate(grid.ks_1D):
            pts, N_k = grid.shell_pts[i]
            if N_k == 0:
                continue
            res = np.sum(field[pts])
            if normalize:
                res /= (grid.l - 1) * k * N_k if k != 0 else 1
            assert res.imag == 0, "compute_by_shell: got imaginary results"
            result_by_shell[i] += res

        return result_by_shell

    def spectrum2D(self, fun: Callable[[dict[str, np.ndarray], np.ndarray], np.ndarray], normalize: bool = True) -> np.ndarray:
        """Spectrum for the quantity calculated by the callback
        Callback takes two args: fields and ks. The first one is grid.fields. The second one is a grid-shaped bool array corresponding to concerned ks.
        The callback should return a summable np.ndarray [observable(k) for k in ks].
        Ex kinetic energy 2D: fun(fields, ks) = ux[k]*conj(ux[k]) + uy[k]*conj(uy[k])

        Returns:
            np.ndarray of the spectrum along each point of
            grid.ks_1D
        TODO update utest
        """
        return self.compute_by_shell2D(fun, normalize=normalize)

    def cumulative_k2D(self, fun: Callable[[dict[str, np.ndarray], np.ndarray], np.ndarray]) -> np.ndarray:
        """Compute the cumulative quantity between wave number 0 and k, defined by the sum over |k'| < k of that quantity
        TODO add utest
        """
        return np.cumsum(self.compute_by_shell(fun))

    def compute_by_shell2D(self, fun: Callable[[dict[str, np.ndarray], np.ndarray], np.ndarray], normalize: bool = True) -> np.ndarray:
        """Structure function for the quantity calculated by the callback
        Callback takes two args: ``fields`` and ``ks``. The first one is ``grid.fields``. The second one is a grid-shaped bool array corresponding to concerned ``ks``.
        The callback should return a summable np.ndarray ``[observable(k) for k in ks]``.
        Ex kinetic energy 2D: ``fun(fields, ks) = ux[k]*conj(ux[k]) + uy[k]*conj(uy[k])``

        Args:
            fun: the function to compute
            normalize: if True, normalize the result on each shell

        Returns:
            np.ndarray of the structure function along each point of
            grid.ks_1D
        TODO: add utest
        """
        grid = self.grid
        result_by_shell = np.zeros((grid.N_points + (1 if grid.k0.any() else 0),))

        for i, k in enumerate(grid.ks_1D):
            pts, N_k = grid.shell_pts[i]
            if N_k == 0:
                continue
            res = np.sum(fun(grid.fields, pts))
            if normalize:
                res /= (grid.l - 1) * k * N_k if k != 0 else 1
            assert res.imag == 0, "compute_by_shell: got imaginary results"
            result_by_shell[i] += res

        return result_by_shell
