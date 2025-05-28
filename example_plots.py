import os
import json
import sys
import numpy as np
import math
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import nibabel as nib
from radiomics import featureextractor
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans, DBSCAN
import plotly.express as px
import flow_vis
from scipy.stats import mode
from matplotlib.patches import Rectangle


params = {
    "pyradiomics": {
        "setting": {
            "binWidth": 25,
            "label": 1,
            "interpolator": "sitkBSpline",
            "resampledPixelSpacing": None,  # Explicitly set as None to match your comment
            "verbose": True
        },
        "imageType": {
            "Original": {}
        },
        "featureClass": {
            "shape": [
                "MeshVolume",
                "VoxelVolume",
                "Maximum3DDiameter",
                "Maximum2DDiameterSlice",
                "Maximum2DDiameterColumn",
                "Maximum2DDiameterRow"
            ],
            "firstorder": [],  # Empty list as specified
            "glcm": [
                "Autocorrelation",
                "JointAverage",
                "Contrast",
                "Correlation"
            ],
            "glrlm": None,  # None means all features are enabled
            "glszm": None,  # Same logic as above
            "gldm": None    # Same logic as above
        }
    }
}


def read_data_from_csv(path):
    # read: subject_name, img_size(x, y, slice), total_frames, ES, ED, img_dir_path from csv file
    df = pd.read_csv(path)
    records = df.to_dict('records')
    return records

def get_volume(img_data, LV_label, RV_label, volume_per_pix):
    vol_list_LV = []
    vol_list_RV = []
    sv_list = []
    ef_list = []
        
    # calculate volumes for each frame, store in List
    for tf in range(img_data.shape[-1]):
        img_3d = img_data[..., tf]
        nz_slc = np.nonzero(np.any(img_3d != 0, axis=(0, 1)))[0]
        img_3d_nz = img_3d[:, :, nz_slc]
            
        # LV
        vol_LV = np.sum(img_3d_nz == LV_label, axis=(0, 1, 2)) * volume_per_pix
        vol_list_LV.append(vol_LV)
            
        # RV
        vol_RV = np.sum(img_3d_nz == RV_label, axis=(0, 1, 2)) * volume_per_pix
        vol_list_RV.append(vol_RV) 
        
    return vol_list_LV, vol_list_RV

def get_diameter(img, img_seg, lb, patient):
    dia_list = []
    for tf in range(img.shape[-1]):
        img_3d = img[..., tf]
        img_3d_seg = img_seg[..., tf]
        nib.save(nib.Nifti1Image(img_3d_seg, affine=np.eye(4)), f"img_data_seg_{patient}.nii.gz")
        nib.save(nib.Nifti1Image(img_3d, affine=np.eye(4)), f"img_data_{patient}.nii.gz")
        extractor = featureextractor.RadiomicsFeatureExtractor(**params["pyradiomics"]["setting"])
        extractor.disableAllFeatures()
        extractor.enableFeaturesByName(shape = params["pyradiomics"]["featureClass"]["shape"])
    
        feature_vector = extractor.execute(f"img_data_{patient}.nii.gz", f"img_data_seg_{patient}.nii.gz", label=lb)
    
        dia = feature_vector["original_shape_Maximum3DDiameter"].item()
        
        dia_list.append(dia)
        
    return dia_list

def tsne(path):
    db = "UKBB"
    df1 = pd.read_csv(path)
    records = df1.to_dict('records')
    vol_list = [record["LVED_MV"] for record in records]
    dia_list = [record["LVES3D"] for record in records]
    # ef_list = [record["LV_EF"] for record in records]
    cls = "LV"
    data = {f"{cls} volume (in mm³)": vol_list, 
            f"{cls} diameter (in mm)": dia_list}
            # "EF": ef_list}
    df = pd.DataFrame(data)
    X = df[[f'{cls} volume (in mm³)', f'{cls} diameter (in mm)']]
    
    tsne = TSNE(n_components=2, random_state=42)
    X_embedded = tsne.fit_transform(X.fillna(X.mean()))

    # Convert to DataFrame for easy plotting
    # Apply t-SNE

    # Cluster the t-SNE embeddings
    dbscan = DBSCAN(eps=2, min_samples=2)  # eps and min_samples may need tuning
    clusters = dbscan.fit_predict(X_embedded)

    # # Create DataFrame for plotting
    df_tsne = pd.DataFrame(X_embedded, columns=['TSNE-1', 'TSNE-2'])
    df_tsne['cluster'] = clusters.astype(str)  # convert to string for hue legend

    # # Plot colored by cluster
    plt.figure(figsize=(8,6))
    sns.scatterplot(x='TSNE-1', y='TSNE-2', hue='cluster', data=df_tsne,
                    palette='Set2', s=10, edgecolor='black', legend=False)

    plt.title(f"2D t-SNE Plot for LV Volume & Diameter by DBSCAN Clusters {db}")
    plt.savefig(f"TSNE_vol-dia_{db}.png")
    # plt.legend(title='Clusters')
    plt.show()
    # Prepare dataframe for plotting
    df_plot = pd.DataFrame(X_embedded, columns=['TSNE-1', 'TSNE-2', 'TSNE-3'])
    df_plot['cluster'] = clusters.astype(str)  # convert cluster labels to string for coloring

    # Interactive 3D scatter plot with Plotly
    fig = px.scatter_3d(df_plot, x='TSNE-1', y='TSNE-2', z='TSNE-3',
                        color='cluster',
                        title=f'3D t-SNE with DBSCAN Clusters for LV Volume, Diameter & Ejection Fraction {db}',
                        labels={'cluster': 'Cluster'},
                        symbol='cluster')

    fig.show()
    
def plot_phase_volume_diameter(title='Phase Plot: Volume vs. Diameter'):
    # 4D segmented image
    patients1 = []
    patients2 = []
    ED_list1 = []
    ED_list2 = []
    ES_list1 = []
    ES_list2 = []
    mm_to_ml_const = 1e-3
    LV_label = 1
    RV_label = 3
    cls = "LV"
    img_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images_raw")
    img_path_seg = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images")
    

    for idx, patient in enumerate(patients2[:1]):
        img_4d_seg = nib.load(os.path.join(img_path_seg, f"{patient}/seg_sa.nii.gz"))
        img_4d = nib.load(os.path.join(img_path, f"{patient}_sa.nii.gz"))
        img_data = img_4d.get_fdata()
        img_data_seg = img_4d_seg.get_fdata()
        voxel_size = np.array(img_4d_seg.header.get_zooms())
        volume_per_pix = voxel_size[0] * voxel_size[1] * voxel_size[2] * mm_to_ml_const
        
        ED = ED_list2[idx]
        ES = ES_list2[idx]
        
        vol_list_LV, vol_list_RV = get_volume(img_data_seg, LV_label, RV_label, volume_per_pix)
        dia_LV = get_diameter(img_data, img_data_seg, LV_label, patient)
        dia_RV = get_diameter(img_data, img_data_seg, RV_label, patient)
    
    
        """ Phase Plot of Volume vs. Diameter over Cardiac Cycles """
        
        data = {f"{cls} volume (in mm³)": vol_list_LV, f"{cls} diameter (in mm)": dia_LV}
        df = pd.DataFrame(data)
        
        # -------------------------------------- JOINT PLOT & HEATMAP -----------------------------

        # # Calculate correlation matrix
        corr = df.corr()

        # # Calculate correlation coefficient for Volume vs Diameter
        corr_vd = np.corrcoef(df[f'{cls} volume (in mm³)'], df[f'{cls} diameter (in mm)'])[0, 1]

        fig, axs = plt.subplots(1, 2, figsize=(14, 6))

        # Scatter plot with regression line (Phase plot substitute for jointplot)
        sns.regplot(x=f'{cls} volume (in mm³)', y=f'{cls} diameter (in mm)', data=df, ax=axs[0], scatter_kws={'alpha':0.6, 'color':'lightblue'}, line_kws={'color':'blue'})
        axs[0].set_title('Volume vs Diameter with Regression Line')
        axs[0].text(0.05, 0.95, f'Corr: {corr_vd:.2f}', transform=axs[0].transAxes, color='black', fontsize=12, weight='bold', verticalalignment='top')

        # Correlation heatmap
        sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5, square=True, cbar_kws={"shrink": 0.75}, ax=axs[1])
        axs[1].set_title('Correlation Heatmap')
        
        # Highlight ED and ES points
        axs[0].scatter(df.loc[ED, f'{cls} volume (in mm³)'], df.loc[ED, f'{cls} diameter (in mm)'], color='orange', s=100, edgecolor='black', label='ED Phase')
        axs[0].scatter(df.loc[ES, f'{cls} volume (in mm³)'], df.loc[ES, f'{cls} diameter (in mm)'], color='red', s=100, edgecolor='black', label='ES Phase')
        axs[0].legend()
        
        # Create joint plot with regression line
        sns.jointplot(x='volume', y='diameter', data=df, kind='reg', height=7, color='royalblue')
        plt.suptitle('Joint Plot of LV Volume vs Diameter', y=1.02)

        plt.tight_layout()
        plt.savefig(f"{cls}-dia-jointplot_{patient}.png", dpi=300)
        plt.show()
        # -------------------------------------- TSNE -----------------------------

        # Prepare the data for t-SNE (only the features, not labels)
        X = df[[f'{cls} volume (in mm³)', f'{cls} diameter (in mm)']]

        # Apply t-SNE
        tsne = TSNE(n_components=2, random_state=42)
        X_embedded = tsne.fit_transform(X)

        # Convert to DataFrame for easy plotting
        df_tsne = pd.DataFrame(X_embedded, columns=['TSNE-1', 'TSNE-2'])
        df_tsne['Label'] = 'Normal'
        df_tsne.loc[ED, 'Label'] = 'ED'
        df_tsne.loc[ES, 'Label'] = 'ES'

        # Plot
        plt.figure(figsize=(8, 6))
        palette = {"Normal": "lightblue", "ED": "orange", "ES": "green"}
        sns.scatterplot(
            x='TSNE-1', y='TSNE-2',
            hue='Label',
            palette=palette,
            data=df_tsne,
            s=100,
            edgecolor='black'
        )

        # Highlight ED and ES
        plt.title("t-SNE Plot of Volume, Diameter, and EF")
        plt.show()
             
def feature_vs_time():
    # 4D segmented image
    patients1 = []
    patients2 = []
    ED_list1 = []
    ED_list2 = []
    ES_list1 = []
    ES_list2 = []
    mm_to_ml_const = 1e-3
    LV_label = 1
    RV_label = 3
    img_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images_raw")
    img_path_seg = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images")
    

    for idx, patient in enumerate(patients1):
        img_4d_seg = nib.load(os.path.join(img_path_seg, f"{patient}/seg_sa.nii.gz"))
        img_4d = nib.load(os.path.join(img_path, f"{patient}_sa.nii.gz"))
        img_data = img_4d.get_fdata()
        img_data_seg = img_4d_seg.get_fdata()
        voxel_size = np.array(img_4d_seg.header.get_zooms())
        volume_per_pix = voxel_size[0] * voxel_size[1] * voxel_size[2] * mm_to_ml_const
        
        ED = ED_list1[idx]
        ES = ES_list1[idx]
        
        # vol_list_LV, vol_list_RV = get_volume(img_data_seg, LV_label, RV_label, volume_per_pix)
        dia_LV = get_diameter(img_data, img_data_seg, LV_label, patient)
        dia_RV = get_diameter(img_data, img_data_seg, RV_label, patient)
        
        # LV Plot
        plt.plot(list(range(len(dia_LV))), dia_LV, marker='o', markersize=4, linestyle='-', label=f'LV 3D diameter')
        plt.scatter(ED, dia_LV[ED], color='red', s=50)
        plt.scatter(ES, dia_LV[ES], color='blue', s=50)
        plt.scatter(ED, vol_list_LV[ED], color='red', s=50)
        plt.scatter(ES, vol_list_LV[ES], color='blue', s=50)
        plt.xlabel("TimeFrame")
        plt.ylabel("LV Volume")
        plt.grid(True)
        plt.axhline(0, color='gray', linestyle='--')
        plt.title("RV and LV Diameters with Cardiac phases")
        plt.legend()
        plt.tight_layout()
        plt.show
        
        # RV Plot
        plt.plot(list(range(len(dia_RV))), dia_RV, marker='o', markersize=4, linestyle='-', label=f'RV 3D diameter')
        plt.scatter(ED, dia_RV[ED], color='red', s=50, label=f'ED:{ED}')
        plt.scatter(ES, dia_RV[ES], color='blue', s=50, label=f'ES:{ES}')
        # plt.scatter(ED, vol_list_RV[ED], color='red', s=50, label=f'ED:{ED}')
        # plt.scatter(ES, vol_list_RV[ES], color='blue', s=50,  label=f'ED:{ES}')
        plt.xlabel("TimeFrame")
        # plt.ylabel("Volume (in mm³)")
        plt.ylabel("Diameter (in mm)")
        plt.grid(True)
        plt.axhline(0, color='gray', linestyle='--')
        # plt.title("Right-ventricle volume with cardiac phase")
        plt.legend(loc='lower right')
        plt.tight_layout()
              
        plt.savefig(os.path.join(f"diameters_vs_frames_{patient}.png"))
        plt.show
        plt.close()
                   
        # plot the list with index
        
        # LV Plot
        plt.plot(list(range(len(vol_list_LV))), vol_list_LV, marker='o', markersize=4, linestyle='-', label=f'LV Volume')
        plt.scatter(ED, vol_list_LV[ED], color='red', s=50)
        plt.scatter(ES, vol_list_LV[ES], color='blue', s=50)
        plt.xlabel("TimeFrame")
        plt.ylabel("LV Volume")
        plt.grid(True)
        plt.axhline(0, color='gray', linestyle='--')
        plt.title("RV and LV volumes with Cardiac phases")
        # plt.legend()
        # plt.tight_layout()
        plt.show
        
        # RV Plot
        plt.plot(list(range(len(vol_list_RV))), vol_list_RV, marker='o', markersize=4, linestyle='-', label=f'RV Volume')
        plt.scatter(ED, vol_list_RV[ED], color='red', s=50, label=f'ED:{ED}')
        plt.scatter(ES, vol_list_RV[ES], color='blue', s=50, label=f'ES:{ES}')
        plt.xlabel("TimeFrame")
        plt.ylabel("Volume")
        plt.grid(True)
        plt.axhline(0, color='gray', linestyle='--')
        # plt.title("Right-ventricle volume with cardiac phase")
        plt.legend(loc='lower right')
        plt.tight_layout()
        plt.show
        
        # LV Plot
        plt.plot(list(range(len(vol_list_LV))), vol_list_LV, marker='o', markersize=4, linestyle='-', label=f'LV Volume')
        plt.scatter(ED, vol_list_LV[ED], color='red', s=50)
        plt.scatter(ES, vol_list_LV[ES], color='blue', s=50)
        # plt.xlabel("TimeFrame")
        # plt.ylabel("LV Volume")
        # plt.grid(True)
        # plt.axhline(0, color='gray', linestyle='--')
        plt.title("RV and LV volumes with Cardiac phases")
        # plt.legend()
        # plt.tight_layout()
        plt.show
        
        # RV Plot
        plt.plot(list(range(len(vol_list_RV))), vol_list_RV, marker='o', markersize=4, linestyle='-', label=f'RV Volume')
        plt.scatter(ED, vol_list_RV[ED], color='red', s=50, label=f'ED:{ED}')
        plt.scatter(ES, vol_list_RV[ES], color='blue', s=50, label=f'ES:{ES}')
        plt.xlabel("TimeFrame")
        plt.ylabel("Volume")
        plt.grid(True)
        plt.axhline(0, color='gray', linestyle='--')
        # plt.title("Right-ventricle volume with cardiac phase")
        plt.legend(loc='lower right')
        plt.tight_layout()
        plt.show
              
        # plt.savefig(os.path.join(f"volumes_vs_frames_{patient}.png"))
        # plt.close()
        
    pass
    
def strain_vs_frames(path1, path2, sub_id):
    records1 = read_data_from_csv(path1)
    # records2 = read_data_from_csv(path2)
    # data_items = [records1[sub_id]]
    data_items = records1
    
    for data_item in data_items:
    
        # plot Radial & circum tgether for same record
        for key, data in data_item.items():
            if 'RadialStrain' in key or 'circumferential' in key.lower():
                data = json.loads(data)
        
                # X-axis
                indices = list(range(len(data)))

                
                label = "GRS" if "RadialStrain" in key else "GCS"
                    
                # Index to highlight
                ED_id = data_item["ED"]
                ED_val = data[ED_id]
                
                ES_id = data_item["ES"]
                ES_val = data[ES_id]
                
                plt.plot(indices, data, marker='o', linestyle='-', label=label)

                # Plot
                if "RadialStrain" in key:
                    plt.scatter(ED_id, ED_val, color='red', s=100)
                    plt.scatter(ES_id, ES_val, color='blue', s=100)
                
                
                if "circumferential" in key.lower():
                    
                    plt.scatter(ED_id, ED_val, color='red', s=100, label=f'ED:{ED_id}')
                    plt.scatter(ES_id, ES_val, color='blue', s=100, label=f'ES:{ES_id}')
                
                # plt.title("for Subject ID: " + str(data_item["sub_id"]))
                plt.xlabel("TimeFrame")
                plt.ylabel("Strain (in %)")
                plt.grid(True)
                plt.axhline(0, color='gray', linestyle='--')
                plt.legend(loc="upper right")
                
        plt.tight_layout()    
        # plt.savefig(os.path.join(f"strain_vs_frames{data_item["Subject_ID"]}.png"))   
        print(f"Plotting for Subject ID: {data_item['Subject_ID']}")
        plt.show()
    
    
    # plot Radial for different records for COMPARE
              
def generate_flow_color_wheel(radius=100):
    """Generate a synthetic optical flow field covering all directions for color wheel legend."""
    x = np.linspace(-radius, radius, 2 * radius)
    y = np.linspace(-radius, radius, 2 * radius)
    u, v = np.meshgrid(x, y)
    flow = np.stack((u, v), axis=-1)

    # Mask out flow vectors with magnitude > radius to make a circular wheel
    mag = np.sqrt(u**2 + v**2)
    flow[mag > radius] = 0

    return flow
            
def plot_flow():
    ED = 48
    flo_f = np.load("/Users/_sa_flo.npz")["flo_all"]
    # (Slc x Tf x MM x NN x 2)
    slc = 5
    flo_ed = flo_f[slc, ED] # (MM x NN x 2)
    flo_b = np.load("_sa_flo_bwd.npy")
    # (slc x MM x NN x 2)
    
    plt.imshow(flow_vis.flow_to_color(flo_ed))
    plt.title("Forward Optical Flow")
    
    
    # Compute the flow magnitude for color bar display
    flow_magnitude = np.linalg.norm(flo_ed[:, :, :], axis=-1)
    
    plt.imshow(flow_magnitude, cmap='RdBu_r', alpha=0.5)
    plt.colorbar(label='Flow Magnitude')
    plt.colorbar("Flow Intensity")
    plt.show()
    plt.savefig(os.path.join("forward_flow_hot.png"))
    plt.close()
        
    # plt.imshow(flow_vis.flow_to_color(flo_b[7, :, :, :]))
    plt.imshow(flo_b[7, :, :, 0], cmap='hot', alpha=0.5)
    plt.title("Backward Flow")
    plt.show()
    plt.savefig(os.path.join("backward_flow_hot.png"))
    plt.close()
     
    # --------------------------------
    # Compute flow magnitude (sqrt(u^2 + v^2))
    flow_magnitude = np.linalg.norm(flo_ed, axis=-1)
    
    # Plot the flow visualization
    plt.figure(figsize=(10, 5))
    
    # Flow visualization
    plt.subplot(1, 2, 1)
    plt.imshow(flow_vis.flow_to_color(flo_ed))
    plt.title(f"Flow Visualization (backward optical flow)")
    
    # Magnitude visualization with color bar
    plt.subplot(1, 2, 2)
    plt.imshow(flow_magnitude, cmap='plasma')
    plt.colorbar(label='Flow Magnitude')
    plt.title(f"Flow Magnitude")
    
    plt.tight_layout()
    plt.show()

def plot_err_ecc_on_raw():
    
    # UKBB
    ES = 48
    Err = np.load("/Users/Err.npz")[f"tf_{ES}"]
    Ecc = np.load("/Users/satya/Desktop/Ecc.npz")[f"tf_{ES}"]
    
    slices = [3, 4, 5, 6]
    # -------------------------------plot Err Ecc over original image ---------------------------------------
    for slc in slices:
        # Display the raw MRI slice
        # UKBB
        raw_image_3d = nib.load("/Users/_sa.nii.gz").get_fdata()[..., ES]
        seg_image_3d = nib.load("/Users/seg_sa.nii.gz").get_fdata()[..., ES]
        
        
        # Display the raw MRI slice
        plt.figure(figsize=(8, 6))
        plt.imshow(raw_image_3d[:, :, slc], cmap='gray', alpha=1)
        plt.title(f"Raw Image with Myocardial Radial Strain Overlay (ED)")
        
        # Extract the myocardial region from the mask
        myo_region = seg_image_3d[:, :, slc] == 2
        
        # Create a transparent overlay: only show strain values in the myocardium region
        strain_overlay = np.ma.masked_array(Err[:, :, slc], mask=~myo_region)
        colored_overlay = plt.imshow(strain_overlay, cmap='plasma', alpha=1)
        
        # Add a colorbar only for the colored region
        plt.colorbar(colored_overlay, label='Strain (in %)')
        plt.tight_layout()
        plt.savefig(f"Err_on_raw_ukbb_p865z{slc}_ED.png")
        plt.show()
       
def err_ecc_on_raw_with_time():
    ES = 24
    ED = 10
    slc = 5
    # # Prepare the figure with 3x3 subplots
    # fig, axes = plt.subplots(3, 3, figsize=(12, 10))
    # fig.tight_layout(pad=2.0)  # Adjust spacing
    
    
    # Assuming ED, ES, and slc are already defined
    frames = list(range(ED, ES + 1))  # or any custom list of timeframes
    n_images = len(frames)

    # Calculate appropriate number of rows and columns (e.g., 4x4, 5x3, etc.)
    n_cols = 5
    n_rows = math.ceil(n_images / n_cols)

    # Prepare the figure
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3, n_rows * 3))
    axes = axes.flatten()  # Flatten to simplify indexing
    fig.tight_layout(pad=2.5)
    
    
    
    for idx, tf in enumerate(list(range(ED, ES+1))):
        if tf >= ED and tf <= ES:
            
            Err = np.load("/Err.npz")[f"tf_{tf}"]
            # Err = Err * 10
            Ecc = np.load("/Ecc.npz")[f"tf_{tf}"]
            
            # Display the raw MRI slice
            raw_image_3d = nib.load("/Users/_sa.nii.gz").get_fdata()[..., tf]
            seg_image_3d = nib.load("/Users/seg_sa.nii.gz").get_fdata()[..., tf]
            
            # Select the subplot
            # ax = axes[idx // 3, idx % 3]
            
            # Plot the raw MRI slice
            ax = axes[idx]
            ax.imshow(raw_image_3d[:, :, slc], cmap='gray', alpha=1)
            
            # Overlay strain values only for the myocardium region
            myo_region = seg_image_3d[:, :, slc] == 2
            strain_overlay = np.ma.masked_array(Err[:, :, slc], mask=~myo_region)
            colored_overlay = ax.imshow(strain_overlay, cmap='plasma', alpha=0.7)
            
            # Title and layout
            if tf == ED:
                ax.set_title(f"ED (TimeFrame {tf})", color='red')
                ax.add_patch(Rectangle((0, 0), raw_image_3d.shape[1], raw_image_3d.shape[0], 
                                    edgecolor='red', fill=False, linewidth=2))
            elif tf == ES:
                ax.set_title(f"ES (TimeFrame {tf})", color='blue')
                ax.add_patch(Rectangle((0, 0), raw_image_3d.shape[1], raw_image_3d.shape[0], 
                                    edgecolor='blue', fill=False, linewidth=2))
            else:
                ax.set_title(f"TimeFrame {tf}")
                
        
                
            # ERR
            # Display the raw MRI slice
            plt.figure(figsize=(8, 6))
            plt.imshow(raw_image_3d[:, :, slc], cmap='gray', alpha=1)
            plt.title(f"Raw Image with Myocardial Circumferential Strain Overlay")
            
            # Extract the myocardial region from the mask
            myo_region = seg_image_3d[:, :, slc] == 2
            
            # Create a transparent overlay: only show strain values in the myocardium region
            strain_overlay = np.ma.masked_array(Ecc[:, :, slc], mask=~myo_region)
            colored_overlay = plt.imshow(strain_overlay, cmap='plasma', alpha=1)
            
            # Add a colorbar only for the colored region
            plt.colorbar(colored_overlay, label='Strain (in %)')
            plt.tight_layout()
            # plt.savefig(f"Ecc_on_raw_ukbb_p0z{slc}")
            # plt.show()

    # Hide any extra axes
    for j in range(idx + 1, len(axes)):
        axes[j].axis('off')
        
    # Add a single colorbar for all subplots
    cbar = fig.colorbar(colored_overlay, ax=axes, orientation='vertical', fraction=0.02, pad=0.04)
    cbar.set_label('Strain (in %)')
    plt.show()
            
def plot_err_ecc_on_raw_vs_frame():
    ED = 1
    Err = np.load("/Err.npz")[f"tf_{ED}"]
    Ecc = np.load("/Ecc.npz")[f"tf_{ED}"]
    # (slc x MM x NN x 2)
    slices = [4, 6, 7, 8]
    # -------------------------------plot Err Ecc over original image ---------------------------------------
    for slc in slices:
        # Display the raw MRI slice
        raw_image_3d = nib.load("/_sa.nii.gz").get_fdata()[..., ED]
        seg_image_3d = nib.load("/seg_sa.nii.gz").get_fdata()[..., ED]
        
        # ERR
        # Display the raw MRI slice
        plt.figure(figsize=(8, 6))
        plt.imshow(raw_image_3d[:, :, slc], cmap='gray', alpha=1)
        plt.title(f"Raw Image with Myocardial Circumferential Strain Overlay")
        
        # Extract the myocardial region from the mask
        myo_region = seg_image_3d[:, :, slc] == 2
        
        # Create a transparent overlay: only show strain values in the myocardium region
        strain_overlay = np.ma.masked_array(Ecc[:, :, slc], mask=~myo_region)
        colored_overlay = plt.imshow(strain_overlay, cmap='plasma', alpha=1)
        
        # Add a colorbar only for the colored region
        plt.colorbar(colored_overlay, label='Strain (in %)')
        plt.tight_layout()
        plt.savefig(f"Ecc_on_raw_ukbb_p0z{slc}")
        plt.show()

def plot_Err_Ecc():
    ES = 10
    # UKBB
    # Err = np.load("")[f"tf_{ES}"]
    # Ecc = np.load("")[f"tf_{ES}"]
    
    # NAKO
    Err = np.load("/Users/Err.npz")[f"tf_{ES}"]
    Ecc = np.load("/Users/Ecc.npz")[f"tf_{ES}"]
    # (slc x MM x NN x 2)
    slc = 5
    # plt.imshow(flow_vis.flow_to_color(Err[:, :, 8]))
    plt.imshow(Err[:, :, slc], cmap='RdBu_r', alpha=1)  # RdBu_r, viridis, plasma
    plt.title("Radial Strain (at End-Systole)")
    plt.colorbar(label='Strain (in %)')
    plt.show()
    # plt.savefig(os.path.join("Err_ES_ukbb.png"), dpi=300)
    plt.close()
        
    # plt.imshow(flow_vis.flow_to_color(flo_b[7, :, :, :]))
    plt.imshow(-2.65 * Ecc[:, :, slc], cmap='RdBu_r', alpha=1)
    plt.colorbar(label='Strain (in %)')
    plt.title("Circumferential Strain (at End-Systole)")
    # plt.show()
    # # plt.savefig(os.path.join("Ecc_ES_ukbb.png"))
    # # plt.close()    

    
    # Ecc
    plt.figure(figsize=(8, 6))
    plt.imshow(raw_image_3d[slc], cmap='gray', alpha=1)
    plt.title(f"Raw MRI with Myocardial Strain Overlay - Slice")
    
    # Overlay the Err strain map (3D, already extracted at slice_idx)
    plt.imshow(Err[:, :, slc], cmap='plasma', alpha=0.6)
    plt.colorbar(label='Strain Intensity')
    
    plt.tight_layout()
    plt.show()
    plt.close()
    
def plot_subject_distribution_with_feature():
    
    
    for db in ["nako", "ukbb"]:
        
        path = f"/ShapeFeatures_{db.upper()}.csv"
        
        x = ["LVES_MV", "LVED_MV",  "LVES3D", "LVED3D", "LV_SV", "LV_EF", "RVES_MV", "RVED_MV", "RVES3D", "RVED3D", "RV_SV", "RV_EF"]
        xv = ["LVES_MV", "LVED_MV", "RVES_MV", "RVED_MV"]
        xd = ["LVES3D", "LVED3D", "RVES3D", "RVED3D"]
        
        y1 = ["LVES3D", "LVED3D"]  # LV diameters
        y2 = ["RVES3D", "RVED3D"]  # RV diameters
        y3 = ["LVES_MV", "LVED_MV"] # LV volumes
        y4 = ["RVES_MV", "RVED_MV"] # RV volumes
        
        column_names = y2
        column_names_display = { "LVES_MV": "Left Ventricle Systolic-Volume (in mm³)",
                                "LVED_MV": "Left Ventricle Diastolic-Volume (in mm³)",
                                "RVES_MV": "Right Ventricle Systolic-Volume (in mm³)",
                                "RVED_MV": "Right Ventricle Diastolic-Volume (in mm³)",
                                
                                "LV_SV": "Left Ventricle Stoke Volume (in mm³)",
                                "RV_SV": "Right Ventricle Stoke Volume (in mm³)",
                                
                                "LV_EF": "Left Ventricle Ejection-Fraction (in %)",
                                "RV_EF": "Right Ventricle Ejection-Fraction (in %)",
        
                                "LVES3D": "Left Ventricle Systolic Maximum 3D diameter (in mm)",
                                "LVED3D": "Left Ventricle Diastolic Maximum 3D diameter (in mm)",
                                "RVES3D": "Right Ventricle Systolic Maximum 3D diameter (in mm)",
                                "RVED3D": "Right Ventricle Diastolic Maximum 3D diameter (in mm)"
                                }
        
        colours = ['#81C784', '#64B5F6', '#FF8A65', '#CE93D8', '#FF9999', '#FFE599', '#81C784', '#64B5F6', '#FF8A65', '#CE93D8', '#FF9999', '#FFE599']
        
        for idx, column_name in enumerate(column_names):
            data = pd.read_csv(path)

            plt.figure(figsize=(10, 5))

            # Choose the type of plot
            plot_type = 'scatter'  # Change to 'dist' for distribution plot

            plt.scatter(data.index, data[column_name])
            plt.title(f'Scatter Plot of {column_name}')
            plt.xlabel('Subjects')
            plt.ylabel(column_name)
            plt.show()
            
            # simple feature vs patients distribution
            sns.kdeplot(data[column_name], fill=True, color=colours[2*idx], linewidth=1.5, alpha=0.6, label=f"{column_name}", bw_adjust=1.0)
            
            # simple feature vs patients distribution
            
            mean_value = np.mean(data[column_name])
            std_value = np.std(data[column_name])
    
            # handle nan, inf
            data[column_name] = pd.to_numeric(data[column_name], errors='coerce')
            data[column_name].replace([np.inf, -np.inf], np.nan, inplace=True)
            data = data.dropna(subset=[column_name])
            
            sns.kdeplot(data[column_name], fill=True, color=colours[2*idx], linewidth=1.0, alpha=0.6, label=f"{column_name}", bw_adjust=1.0)
            plt.title(f'Gaussian KDE Plot of {column_names_display[column_name]}')
            plt.xlabel(column_names_display[column_name])
            plt.ylabel('Patient Distribution')
            plt.savefig(f"GKde_{column_name}_{db}.png", dpi=300, bbox_inches='tight')
            
            # Plot mean line 
            plt.axvline(mean_value, color='red', linestyle='--', linewidth=1.0)
            plt.axvline(mean_value, color='red', linestyle='--', linewidth=1.0, label=f'Mean: {mean_value:.2f}')
            
            # Plot ±1 standard deviation lines & median line
            plt.axvline(mean_value - std_value, color='blue', linestyle='--', linewidth=1.0, label=f'-1σ: {mean_value - std_value:.2f}')
            plt.axvline(mean_value + std_value, color='blue', linestyle='--', linewidth=1.0, label=f'+1σ: {mean_value + std_value:.2f}')
            
            # # Annotate the lines and enable the grid
            plt.legend()
            plt.grid(True, linestyle='--', alpha=0.7)  # Grid lines for better readability
            
            # Save and show the plot
            plt.savefig(f"GKde_{column_name}_{db}.png", dpi=300, bbox_inches='tight')
            plt.show()
            
            # ---------------- mullti-feature plot -----------------
        plt.title(f'Gaussian KDE Plot of ES & ED Right-ventricular maximum diameters - {db.upper()}')
        plt.xlabel("RV maximum diameter (in mm)")
        plt.ylabel('Patient Distribution')
        plt.legend(title='Shape-Features')
        plt.savefig(f"GKde_RV_ESED_diameters_{db}.png", dpi=300, bbox_inches='tight')
        plt.show()
 
def get_min_max_dim():
    db = "ukbb"
    path = f"/SubjectList_{db.lower()}.csv"
    records = read_data_from_csv(path)
    x, y, z = [], [], []
    for record in records:
        x.append(record["x"])
        y.append(record["y"])
        z.append(record["slc"])
    
    print(f"max >>> x:{max(x)}, y:{max(y)}, z:{max(z)}")
    print(f"min >>> x:{min(x)}, y:{min(y)}, z:{min(z)}")
        

    
if __name__ == "__main__":
    db = "ukbb"
    shape_path_nako = f""
    strain_path1 = f""
    strain_path2 = f""
    subjects_dict = read_data_from_csv(shape_path_nako)
    plot_subject_distribution_with_feature()
    feature_vs_time()
    plot_phase_volume_diameter()
    tsne(shape_path_nako)
    strain_vs_frames(strain_path1, strain_path2, 1)
    plot_Err_Ecc()
    plot_flow()
    plot_err_ecc_on_raw()
    get_min_max_dim()
    err_ecc_on_raw_with_time()
    