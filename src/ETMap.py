
import IMP
import IMP.em
import IMP.algebra
from sys import exit
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
import IMP.atom
import IMP.core
import IMP.isd.gmm_tools
from sklearn.mixture import GaussianMixture
from sklearn.mixture._gaussian_mixture import _compute_precision_cholesky  # fallback noted below

class MapLoader:

	def __init__(self):

		return

	def load_ET_map(self, input_map_path: str, voxel_size: int | None = None) -> None:
		"""
		Loads a density map for processing.
		
		Args:
			input_map_path (str): Path to the input density map file.
			voxel_size (int, optional): Size of each voxel (default is determined from the map).
		"""
		self.input_map_path = input_map_path
		
		try:
			self.dmap = IMP.em.read_map(self.input_map_path)
			
			print("\nInput Map path:",self.input_map_path)

		except Exception as e:
			print(e)
			exit(1)

		if voxel_size==None:
			self.voxel_size = self.dmap.get_spacing()
		else:
			self.voxel_size = voxel_size
		
		print("Voxel size of the map:",self.voxel_size)

		self.bb = IMP.em.get_bounding_box(self.dmap)
		print("Bounding Box:",self.bb)

		self.num_vox = self.dmap.get_header().get_number_of_voxels()
		print("Number of Voxels:",self.num_vox)

		print("\n")

		return


	def get_num_voxels(self):
		return self.num_vox

	def get_bounding_box(self):
		return self.bb

	def get_voxel_size(self):
		return self.voxel_size

	def set_voxel_size(self, value):
		self.voxel_size=value


	def create_density_from_pdb(self, pdbfile, resolution, ref_vox, vox_size, bounding_box):
		
		m = IMP.Model()
		sel = IMP.atom.NonWaterPDBSelector()
		mh = IMP.atom.read_pdb(pdbfile, m, sel)
		IMP.atom.add_radii(mh)
		ps = IMP.core.get_leaves(mh)

		dmap_pdb = IMP.em.particles2density(ps, resolution, vox_size)

		self.dmap = IMP.em.create_density_map(bounding_box, vox_size)

		number_of_voxels = dmap_pdb.get_header().get_number_of_voxels()
		dmap_pdb_voxsize = dmap_pdb.get_spacing()

		for vox in range(0,number_of_voxels):
			xcoord = dmap_pdb.get_location_in_dim_by_voxel(vox,0) 
			ycoord = dmap_pdb.get_location_in_dim_by_voxel(vox,1)
			zcoord = dmap_pdb.get_location_in_dim_by_voxel(vox,2)

			xyz_val = dmap_pdb.get_value(vox)
			try:
				self.dmap.set_value(xcoord, ycoord, zcoord, xyz_val)
			except:
				pass
			

		return

	def combine_multiple_masks_contiguos(self, masklist, bounding_box, vox_size, number_of_voxels, outputmapname):

		self.dmap = IMP.em.create_density_map(bounding_box, vox_size)
		for vox in range(number_of_voxels):

			xcoord = self.dmap.get_location_in_dim_by_voxel(vox,0) 
			ycoord = self.dmap.get_location_in_dim_by_voxel(vox,1)
			zcoord = self.dmap.get_location_in_dim_by_voxel(vox,2)

			xyz_mask_vals = []
			for mask, mthresh, binary_state in masklist:

				val = mask.dmap.get_value(xcoord, ycoord, zcoord)
				norm_val = min(1.0, val / mthresh)
				xyz_mask_vals.append(norm_val)

			# average or max
			xyz_maskval = max(xyz_mask_vals)   # "occupied if any"
			# or: xyz_maskval = np.mean(xyz_mask_vals)
			self.dmap.set_value(xcoord, ycoord, zcoord, xyz_maskval)

		self.write_map_to_file(outputmapname)

	def combine_multiple_masks_contiguos_old(self, masklist, bounding_box, vox_size, number_of_voxels, outputmapname):

		self.dmap = IMP.em.create_density_map(bounding_box, vox_size)
		for vox in range(number_of_voxels):

			xcoord = self.dmap.get_location_in_dim_by_voxel(vox,0) 
			ycoord = self.dmap.get_location_in_dim_by_voxel(vox,1)
			zcoord = self.dmap.get_location_in_dim_by_voxel(vox,2)

			xyz_mask_vals = []; BlankMask=1.0
			for mask, mthresh, binary_state in masklist:

				if binary_state == 0:  # this mask blanks out regions
					val = mask.dmap.get_value(xcoord, ycoord, zcoord)
					xyz_mask_vals.append(0.0)
					if val > mthresh:
						BlankMask=0.0
						break
					
				else:
					val = mask.dmap.get_value(xcoord, ycoord, zcoord)
					norm_val = min(1.0, val / mthresh)
					xyz_mask_vals.append(norm_val)

			# average or max
			xyz_maskval = BlankMask*max(xyz_mask_vals)   # "occupied if any"
			# or: xyz_maskval = np.mean(xyz_mask_vals)
			self.dmap.set_value(xcoord, ycoord, zcoord, xyz_maskval)

		self.write_map_to_file(outputmapname)

	def combine_multiple_masks_binary(self, masklist, bounding_box, vox_size, number_of_voxels, outputmapname):
		self.dmap = IMP.em.create_density_map(bounding_box, vox_size)
		for vox in range(number_of_voxels):
			x = self.dmap.get_location_in_dim_by_voxel(vox, 0)
			y = self.dmap.get_location_in_dim_by_voxel(vox, 1)
			z = self.dmap.get_location_in_dim_by_voxel(vox, 2)

			# Combine as binary OR
			val = 0.0
			for mask, mthresh in masklist:
				if mask.dmap.get_value(x, y, z) > mthresh:
					val = 1.0
					break  # already occupied
			self.dmap.set_value(x, y, z, val)

		self.write_map_to_file(outputmapname)

	def subtract_masks_from_map(self, mask, mthresh, outputmapname):
		
		for vox in range(self.num_vox):
			x = self.dmap.get_location_in_dim_by_voxel(vox, 0)
			y = self.dmap.get_location_in_dim_by_voxel(vox, 1)
			z = self.dmap.get_location_in_dim_by_voxel(vox, 2)

			if mask.dmap.get_value(x, y, z) > mthresh:
				self.dmap.set_value(x, y, z, 0.0)

		self.write_map_to_file(outputmapname)


	def get_data_in_numpyarray(self, lowresmask=None):

		if lowresmask==None:
			self.data = np.zeros((self.get_num_voxels(), 4))  # columns: x, y, z, intensity

			for vox in range(0,self.get_num_voxels()):
				xcoord = self.dmap.get_location_in_dim_by_voxel(vox,0)
				ycoord = self.dmap.get_location_in_dim_by_voxel(vox,1)
				zcoord = self.dmap.get_location_in_dim_by_voxel(vox,2)
				xyz_val = self.dmap.get_value(vox)
				self.data[vox] = [xcoord, ycoord, zcoord, xyz_val]

		elif lowresmask!=None:
			self.data = np.zeros((self.get_num_voxels(), 5))  # columns: x, y, z, intensity, maskintensity
			
			for vox in range(0,self.get_num_voxels()):
				xcoord = self.dmap.get_location_in_dim_by_voxel(vox,0)
				ycoord = self.dmap.get_location_in_dim_by_voxel(vox,1)
				zcoord = self.dmap.get_location_in_dim_by_voxel(vox,2)
				xyz_val = self.dmap.get_value(vox)
				xyz_maskval = lowresmask.dmap.get_value(xcoord, ycoord, zcoord)
				self.data[vox] = [xcoord, ycoord, zcoord, xyz_val, xyz_maskval]
		#Example:
		#coords = data[:, :3]
		#intensities = data[:, 3]

		return self.data

	def sample_weighted_OLD(self, coords, intensities, sample_size=50000, threshold=None):
		
		intensities = np.clip(intensities, a_min=0, a_max=None)
		total = intensities.sum()
		if total == 0:
			raise ValueError("All intensity values are zero.")
		probs = intensities / total
		indices = np.random.choice(len(coords), size=sample_size, p=probs, replace=True)
		return coords[indices]

	def sample_weighted(self, coords, intensities, sample_size=50000, threshold=None):
		
		if threshold is not None:
			
			indices_t = intensities>=threshold
			coords = coords[indices_t]
			intensities = intensities[indices_t]

		total = intensities.sum()

		print("Number of voxels above threshold",intensities.shape)

		if total == 0:
			raise ValueError("All intensity values are zero.")
		probs = intensities / total
		
		indices = np.random.choice(len(coords), size=sample_size, p=probs, replace=True)
		return coords[indices]

	def model_map_as_gmm(self, coords, intensities, n_components, sample_size, threshold=None):

		self.n_components = n_components
		
		sampled_points = self.sample_weighted(coords, intensities, sample_size=sample_size, threshold=threshold)

		self.gmm = GaussianMixture(n_components=self.n_components, covariance_type='full', max_iter=500, random_state=0)

		self.gmm.fit(sampled_points)

		return self.gmm, sampled_points


	def rot_z(self, theta):
		c, s = np.cos(theta), np.sin(theta)
		return np.array([[c, -s, 0],
						 [s,  c, 0],
						 [0,  0, 1]], dtype=float)

	def rotate_points_z(self, P, theta):
		R = self.rot_z(theta)
		return P @ R.T

	def rotate_cov_z(self, S, theta):
		R = self.rot_z(theta)
		return R @ S @ R.T

	def select_cn_asu(self, coords, intensities, n=8, phi0=0.0):
		"""Pick the wedge [phi0, phi0 + 2π/n) in xy-plane as ASU."""
		phi = (np.arctan2(coords[:,1], coords[:,0]) - phi0) % (2*np.pi)
		mask = phi < (2*np.pi / n)
		return coords[mask], intensities[mask]

	def model_map_as_gmm_c8(self, coords, intensities,n_components_asu, sample_size, threshold=None,phi0=0.0):
		# 1) Choose ASU
		coords_asu, intens_asu = self.select_cn_asu(coords, intensities, n=8, phi0=phi0)

		# 2) Sample by intensity
		sampled_asu = self.sample_weighted(coords_asu, intens_asu,
										   sample_size=sample_size,
										   threshold=threshold)

		# 3) Fit GMM in ASU
		base = GaussianMixture(n_components=n_components_asu,
							   covariance_type='full',
							   reg_covar=1e-6, random_state=0)
		base.fit(sampled_asu)

		# 4) Replicate parameters to full C8
		means_full, covs_full, weights_full = [], [], []
		for j in range(n_components_asu):
			mu, Sj, wj = base.means_[j], base.covariances_[j], base.weights_[j]
			for k in range(8):
				theta = 2*np.pi * k/8
				means_full.append( self.rotate_points_z(mu[None, :], theta)[0] )
				covs_full.append( self.rotate_cov_z(Sj, theta) )
				weights_full.append( wj / 8.0 )  # equal share per symmetry mate

		means_full = np.asarray(means_full)
		covs_full = np.asarray(covs_full)
		weights_full = np.asarray(weights_full)

		# 5) Package as a scikit-learn GMM object
		self.n_components = 8 * n_components_asu
		self.gmm = GaussianMixture(n_components=self.n_components,
								   covariance_type='full')
		# Set learned parameters directly
		self.gmm.weights_ = weights_full
		self.gmm.means_ = means_full
		self.gmm.covariances_ = covs_full
		try:
			self.gmm.precisions_cholesky_ = _compute_precision_cholesky(covs_full, 'full')
		except Exception:
			# Fallback if private API moves: compute by hand
			self.gmm.precisions_cholesky_ = np.stack(
				[np.linalg.cholesky(np.linalg.inv(S)) for S in covs_full], axis=0
			)
		self.gmm.converged_ = True  # we’re constructing the final params

		return self.gmm, sampled_asu


	def plot_map_as_scatter(self, sampled_points, oname, show=True):

		fig = plt.figure()
		ax = fig.add_subplot(111, projection='3d')
		ax.scatter(sampled_points[:,0],sampled_points[:,1],sampled_points[:,2], c='blue', marker='o')
		plt.savefig(oname)
		if show==True:
			plt.show()
		plt.close()

		return



	def combine_gmms(self, gmm_list):
		"""
		Combine multiple GMMs into a single model representation.

		Returns:
			combined_weights: np.ndarray of shape (total_components,)
			combined_means: np.ndarray of shape (total_components, 3)
			combined_covs: np.ndarray of shape (total_components, 3, 3)
		"""
		all_weights = []
		all_means = []
		all_covs = []

		total_weight = sum([gmm.weights_.sum() for gmm in gmm_list])

		for gmm in gmm_list:
			w = gmm.weights_ * (1.0 / total_weight)  # Normalize all weights globally
			all_weights.append(w)
			###all_weights.append(gmm.weights_)
			all_means.append(gmm.means_)
			all_covs.append(gmm.covariances_)

		combined_weights = np.concatenate(all_weights, axis=0)
		combined_means = np.vstack(all_means)
		combined_covs = np.vstack(all_covs)

		return combined_weights, combined_means, combined_covs


	def print_gmm_data(self):

		# === Step 5: Output model parameters ===
		print("Fitted GMM with", self.n_components, "components.")
		print("\nMeans:\n", self.gmm.means_)
		print("\nCovariances:\n", self.gmm.covariances_)
		print("\nWeights:\n", self.gmm.weights_)

		return

	def sanitize_covariance(self, cov):
		# Ensure it's symmetric
		cov = 0.5 * (cov + cov.T)
		
		# Eigen decomposition
		eigvals, eigvecs = np.linalg.eigh(cov)

		# Check for negative or very small eigenvalues
		eigvals = np.clip(eigvals, 1e-5, None)

		# Reconstruct sanitized covariance
		return eigvecs @ np.diag(eigvals) @ eigvecs.T

	def format_gmm_output(self, weights, means, covariances):
		lines = ["#|num|weight|mean|covariance matrix|"]
		for i, (w, mean, cov) in enumerate(zip(weights, means, covariances), 1):

			cov = self.sanitize_covariance(cov)

			mean_str = " ".join(f"{x:.6f}" for x in mean)
			# Flatten covariance matrix in row-major order
			cov_str = " ".join(f"{cov[r, c]:.10f}" for r in range(3) for c in range(3))
			line = f"|{i}|{w:.20f}|{mean_str}|{cov_str}|"
			lines.append(line)
		return "\n".join(lines)


	def plot_voxel_values(self) -> None:
		"""
		Plots the histogram of voxel intensity values in the density map.
		"""
		vals = [self.dmap.get_value(vox) for vox in range(self.dmap.get_header().get_number_of_voxels())]
		plt.hist(vals, log=True)
		plt.xlabel("Value")
		plt.ylabel("Frequency (log scale)")
		plt.show()

	def write_map_to_file(self, outmap_fname: str) -> None:
		"""
		Saves the density map to a file.
		
		Args:
			outmap_fname (str): Filename to save the density map.
		"""

		print(f"Saving map in file:{outmap_fname}")
		
		IMP.em.write_map(self.dmap, outmap_fname)

		return


	def create_map_from_txt(self, input_gmm, ref_mrc, vox_size):

		self.particles=[]
		out_prefix = input_gmm.split('.txt')[0]

		mdl = IMP.Model()
		gmms = IMP.isd.gmm_tools.decorate_gmm_from_text(input_gmm, self.particles, mdl)

		print("Total number of gmm components:", len(self.particles))

		# Get bounding box
		ref_map = IMP.em.read_map(ref_mrc,IMP.em.MRCReaderWriter())
		bb = IMP.em.get_bounding_box(ref_map)

		# Write mrc
		IMP.isd.gmm_tools.write_gmm_to_map(self.particles, out_prefix+'.mrc',vox_size)

		return


	def Get_Stats_For_Gmm(self, index):

		p = self.particles[index]

		shape = IMP.core.Gaussian(p).get_gaussian()
		covar=[c for row in IMP.algebra.get_covariance(shape) for c in row]
		mean=list(shape.get_center())

		print(IMP.core.Gaussian(p).get_gaussian())
		print(IMP.core.Gaussian(p).get_local_covariance())
		print(IMP.core.Gaussian(p).get_variances())
		print("Weight:",IMP.atom.Mass(p).get_mass())

		return
