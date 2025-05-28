"""

This script is used to load and visualize medical imaging data, specifically NIfTI files. This is for testing and debugging purposes, allowing users to explore different datasets and visualize the segmentation results.

"""

import os
import numpy as np
import nibabel as nib
import matplotlib.pylab as plt
import SimpleITK as sitk

NAKO_FILE_PATH = "/mnt/qdata/rawdata/NAKO_706/NAKO_706_MRT/processed/Cine-SSFP-SAX/seg/"
UKBB_FILE_PATH = "/mnt/qdata/rawdata/UKBIOBANK/ukbdata_70k/sa_heart/processed/seg/"
AYA_FILE_PATH = "/home/raghoul1/MOPNet_example_results/segmentation/"

NAKO_FILE_PATH_RAW = "/mnt/qdata/rawdata/NAKO_706/NAKO_706_nifti/Cine-SSFP-SAX/"
UKBB_FILE_PATH_RAW = "/mnt/qdata/rawdata/UKBIOBANK/ukbdata_70k/sa_heart/raw/"

nako_error_file_path = "/home/students/studpradh1/Code/MOPNet_bak/error_IDs_NAKO.txt"
ukbb_error_file_path = "/home/students/studpradh1/Code/MOPNet_bak/error_IDs_UKBB.txt"

# done
err_id_nako_oi = ['100060_Cine-SSFP-SAX', '100469_Cine-SSFP-SAX', '100674_Cine-SSFP-SAX', '100837_Cine-SSFP-SAX', '100977_Cine-SSFP-SAX', '100979_Cine-SSFP-SAX', '101344_Cine-SSFP-SAX', '101698_Cine-SSFP-SAX', '101857_Cine-SSFP-SAX', '101871_Cine-SSFP-SAX', '102114_Cine-SSFP-SAX', '102392_Cine-SSFP-SAX', '102428_Cine-SSFP-SAX', '102694_Cine-SSFP-SAX', '102762_Cine-SSFP-SAX', '103493_Cine-SSFP-SAX', '103574_Cine-SSFP-SAX', '103669_Cine-SSFP-SAX', '104061_Cine-SSFP-SAX', '104352_Cine-SSFP-SAX', '104399_Cine-SSFP-SAX', '104913_Cine-SSFP-SAX', '105196_Cine-SSFP-SAX', '105551_Cine-SSFP-SAX', '105630_Cine-SSFP-SAX', '105914_Cine-SSFP-SAX', '105975_Cine-SSFP-SAX', '106041_Cine-SSFP-SAX', '106161_Cine-SSFP-SAX', '106421_Cine-SSFP-SAX', '106870_Cine-SSFP-SAX', '107031_Cine-SSFP-SAX', '107219_Cine-SSFP-SAX', '107375_Cine-SSFP-SAX', '107639_Cine-SSFP-SAX', '107789_Cine-SSFP-SAX', '108291_Cine-SSFP-SAX', '108528_Cine-SSFP-SAX', '108551_Cine-SSFP-SAX', '108698_Cine-SSFP-SAX', '109048_Cine-SSFP-SAX', '109237_Cine-SSFP-SAX', '109624_Cine-SSFP-SAX', '110184_Cine-SSFP-SAX', '110574_Cine-SSFP-SAX', '110645_Cine-SSFP-SAX', '111301_Cine-SSFP-SAX', '111384_Cine-SSFP-SAX', '111394_Cine-SSFP-SAX', '111565_Cine-SSFP-SAX', '111644_Cine-SSFP-SAX', '112864_Cine-SSFP-SAX', '113678_Cine-SSFP-SAX', '114030_Cine-SSFP-SAX', '115129_Cine-SSFP-SAX', '115415_Cine-SSFP-SAX', '116138_Cine-SSFP-SAX', '117243_Cine-SSFP-SAX', '117453_Cine-SSFP-SAX', '118168_Cine-SSFP-SAX', '118437_Cine-SSFP-SAX', '118626_Cine-SSFP-SAX', '119038_Cine-SSFP-SAX', '119057_Cine-SSFP-SAX', '119153_Cine-SSFP-SAX', '119460_Cine-SSFP-SAX', '119507_Cine-SSFP-SAX', '121156_Cine-SSFP-SAX', '121620_Cine-SSFP-SAX', '121650_Cine-SSFP-SAX', '121918_Cine-SSFP-SAX', '122003_Cine-SSFP-SAX', '122522_Cine-SSFP-SAX', '122779_Cine-SSFP-SAX', '122791_Cine-SSFP-SAX', '123253_Cine-SSFP-SAX', '123295_Cine-SSFP-SAX', '123389_Cine-SSFP-SAX', '123698_Cine-SSFP-SAX', '124434_Cine-SSFP-SAX', '124881_Cine-SSFP-SAX', '125332_Cine-SSFP-SAX', '125419_Cine-SSFP-SAX', '125471_Cine-SSFP-SAX', '125744_Cine-SSFP-SAX', '125982_Cine-SSFP-SAX', '126222_Cine-SSFP-SAX', '128761_Cine-SSFP-SAX', '129368_Cine-SSFP-SAX', '129770_Cine-SSFP-SAX', '130282_Cine-SSFP-SAX', '130380_Cine-SSFP-SAX', '130982_Cine-SSFP-SAX', '131072_Cine-SSFP-SAX', '131110_Cine-SSFP-SAX', '131188_Cine-SSFP-SAX', '131217_Cine-SSFP-SAX']
# done
err_id_nako_lbnf = ['101942_Cine-SSFP-SAX', '108352_Cine-SSFP-SAX', '111629_Cine-SSFP-SAX', '115013_Cine-SSFP-SAX', '116751_Cine-SSFP-SAX', '123429_Cine-SSFP-SAX', '124062_Cine-SSFP-SAX', '124086_Cine-SSFP-SAX', '124703_Cine-SSFP-SAX', '125632_Cine-SSFP-SAX', '127915_Cine-SSFP-SAX', '128169_Cine-SSFP-SAX', '128810_Cine-SSFP-SAX', '100469_Cine-SSFP-SAX', '129770_Cine-SSFP-SAX']
# TODO
err_id_nako_nseg = ['114435_Cine-SSFP-SAX', '115211_Cine-SSFP-SAX', '118476_Cine-SSFP-SAX', '124779_Cine-SSFP-SAX', '126213_Cine-SSFP-SAX']

# done
err_id_ukbb_oi = ['1348218_2', '1424309_2', '1442210_2', '1668754_2', '1698511_2', '1752872_2', '1813466_2', '2049181_2', '2109937_2', '2114454_2', '2235803_2', '2308008_2', '2347667_2', '2664226_2', '2730260_2', '2739235_2', '2779573_2', '2894121_2', '3017631_2', '3056756_2', '3100488_2', '3253314_2', '3575123_2', '3634871_2', '3670443_2', '3779632_3', '3793496_2', '3873183_2', '3925501_2', '4038682_2', '4236699_2', '4317131_2', '4357965_2', '4369368_2', '4573823_2', '4612406_2', '5282247_2', '5313536_2', '5333880_2', '5449776_2', '5455554_2']
# done
err_id_ukbb_lbnf = ['1017768_2', '1096040_2', '1107689_2', '1125746_2', '1135742_2', '1144432_2', '1156037_2', '1294291_2', '1539214_2', '1546823_2', '1722770_2', '1770140_2', '1825234_2', '1862750_2', '1871463_2', '1955700_2', '2027985_2', '2046918_2', '2172996_3', '2176834_2', '2250423_2', '2273401_2', '2308257_2', '2380307_2', '2476273_2', '2512727_2', '2644272_2', '2709409_2', '2739642_2', '2819182_2', '2862240_2', '2870401_3', '3074569_2', '3287239_2', '3420430_2', '3478974_2', '3490384_2', '3532498_2', '3533284_2', '3609633_2', '3857492_2', '3868567_2', '3895810_2', '3958246_2', '3961237_2', '4018648_2', '4023000_2', '4034576_2', '4120623_2', '4121976_2', '4143613_2', '4282807_2', '4337134_2', '4833286_2', '4849287_2', '4864027_2', '4867746_2', '4880618_2', '5048898_2', '5106502_2', '5459595_2']
# TODO
err_id_ukbb_nseg = ['1017569_2', '1066140_2', '1163000_2', '1738720_2', '2035345_2', '2098445_2', '2167719_2', '2195916_2', '2207791_2', '2471856_2', '2645669_2', '2770350_2', '2886327_2', '2921661_2', '3008663_2', '3036062_2', '3038403_2', '3057334_2', '3124466_2', '3290455_2', '3403542_2', '3494552_2', '3623570_2', '3713455_3', '3950525_2', '4090116_2', '4098136_2', '4105247_2', '4108049_2', '4115911_2', '4260891_2', '4576222_2', '4602457_2', '4632847_2', '4637290_2', '4705594_2', '5026940_2', '5049224_2']
# TODO
err_id_ukbb_1v = ['1162978_2']


def load_nii_data_ank():
    patient_t1 = "105627_00.nii.gz"  # first data point
    patient2_t1 = "105840_0003.nii.gz"
    # patient_p = "3619040_2.nii.gz"
    seg_file_path_r = "/home/students/studsenan1/data/NAKO_194_sliced/mul_1/validation/"
    file_path="/mnt/qdata/rawdata/NAKO_194/NAKO_194_MRI_NIFTI/3D_GRE_TRA_W_COMPOSED/"
    # seg_file_path_p = "/mnt/qdata/rawdata/UKBIOBANK/ukbdata_70k/t1_brain/processed"
    img_t1 = nib.load(os.path.join(seg_file_path_r, patient_t1))  # 156 x 192 x 11 x 25
    img2_t1 = nib.load(os.path.join(file_path, patient2_t1))
    # img_p = nib.load(os.path.join(seg_file_path_p, patient_p))  # 156 x 192 x 11 x 25
    
    # image data values
    img_t1_data = img_t1.get_fdata()  # 156 x 192 x 11 x 25
    # img_p_data = img_p.get_fdata()  # 156 x 192 x 11 x 25
    

    # plt.figure(figsize=(50,50))
    # plt.subplot(2, 2, 1); plt.imshow(img_t1_data[:,:,40], cmap='gray'); plt.title('Raw image ED')
    # plt.subplot(2, 2, 2); plt.imshow(img_p_data[:,:,50], cmap='gray'); plt.title('Raw image ES')
    # plt.subplot(2, 2, 3); plt.imshow(img_t1_data[:,:,160], cmap='gray'); plt.title('Raw image ED')
    # plt.subplot(2, 2, 4); plt.imshow(img_p_data[:,:,156], cmap='gray'); plt.title('Raw image ES')
    
    pass

def load_aya_data():
    seg_file_path = "/home/raghoul1/MOPNet_example_results/segmentation/"
    patient_file_ED = "Sub0093_frame12.nii.gz"
    patient_file_ES = "Sub0093_frame24.nii.gz"
    img_ED = nib.load(os.path.join(seg_file_path, patient_file_ED))  # 11 x 192 x 156
    img_ES = nib.load(os.path.join(seg_file_path, patient_file_ES))  # 11 x 192 x 156
    shape_ED, shape_ES = img_ED.shape, img_ES.shape
    
    # image data values
    img_data_ED = img_ED.get_fdata()
    img_data_ES = img_ES.get_fdata()
    
    #plot the images
    # plt.subplot(shape_ED[0], 2)
    # pic_count = 1
    # for i in range(0, shape_ED[0]):
    #     plt.figure(figsize=(50,50))
    #     plt.subplot(shape_ED[0], 2, pic_count); plt.imshow(img_data_ED[i,:,:], cmap='gray'); plt.title('Segmented image ED')
    #     pic_count+=1
    #     plt.subplot(shape_ED[0], 2, pic_count); plt.imshow(img_data_ES[i,:,:], cmap='gray'); plt.title('Segmented image ES')
    #     pic_count+=1
    #     plt.show()
    
    plt.figure(figsize=(5,5))
    plt.imshow(img_data_ED[4,:,:], cmap='gray'); plt.title('Segmented image ED')
    plt.show()
        
def load_t_cine_2d_data(is_tf = False, is_st = False):
    patient_id = "Sub0093"  # first data point
    seg_file_path = "/mnt/qdata/rawdata/CINE/2D_segmentation/"
    img_epi = nib.load(os.path.join(seg_file_path, "{}_LV_Epi.nii".format(patient_id)))  # 156 x 192 x 11 x 25
    img_endo = nib.load(os.path.join(seg_file_path, "{}_LV_Endo.nii".format(patient_id)))  # 156 x 192 x 11 x 25
    
    # image data values
    img_sa_epi = img_epi.get_fdata()  # 156 x 192 x 11 x 25
    img_sa_endo = img_endo.get_fdata()  # 156 x 192 x 11 x 25
    
    
    #plot the images across Time-Frames
    if is_tf:
        slice_num = 3,  # particular slice number to plot the img
        # get img data for particular slice across all Time-Frames
        img_sa_epi_st = np.squeeze(img_sa_epi[:,:,slice_num,:])  # 156 x 192 x 25
        img_sa_endo_st = np.squeeze(img_sa_endo[:,:,slice_num,:])  # 156 x 192 x 25
        
        pic_count = 1
        for i in range(0, img_sa_epi_st.shape[-1]):
            plt.figure(figsize=(50,50))
            plt.subplot(img_sa_epi_st.shape[-1], 1, pic_count); plt.imshow(img_sa_epi_st[:,:,i], cmap='gray'); plt.title('Segmented image Epi Sequence')
            pic_count+=1
            # plt.subplot(img_sa_epi_st.shape[-1], 2, pic_count); plt.imshow(img_sa_endo_st[:,:,i], cmap='gray'); plt.title('Segmented image Endo Sequence')
            # pic_count+=1
            
        
    #plot the images accros Slice-Thickness, when is_tf = False
    else:
        # get img data from ES & ED frames
        img_sa_epi_ED = img_sa_epi[:,:,:,12]
        img_sa_epi_ES = img_sa_epi[:,:,:,24]
        img_sa_endo_ED = img_sa_endo[:,:,:,12]
        img_sa_endo_ES = img_sa_endo[:,:,:,24]
            
        pic_count = 1
        # for i in range(0, img_sa_epi.shape[-2]):
        #     plt.figure(figsize=(50,50))
        #     plt.subplot(img_sa_epi.shape[-2], 4, pic_count); plt.imshow(img_sa_epi_ED[:,:,i], cmap='gray'); plt.title('Segmented image EPI-EndDiastole')
        #     pic_count+=1
        #     plt.subplot(img_sa_epi.shape[-2], 4, pic_count); plt.imshow(img_sa_epi_ES[:,:,i], cmap='gray'); plt.title('Segmented image EPI-EndSystole')
        #     pic_count+=1
        #     plt.subplot(img_sa_epi.shape[-2], 4, pic_count); plt.imshow(img_sa_endo_ED[:,:,i], cmap='gray'); plt.title('Segmented image ENDO-EndDiastole')
        #     pic_count+=1
        #     plt.subplot(img_sa_epi.shape[-2], 4, pic_count); plt.imshow(img_sa_endo_ES[:,:,i], cmap='gray'); plt.title('Segmented image ENDO-EndSystole')
        #     pic_count+=1
        #     plt.show()  
        
        for i in range(0, 11):
            plt.figure(figsize=(50,50))
            plt.subplot(11, 2, pic_count); plt.imshow(img_sa_epi_ES[:,:,i], cmap='gray'); plt.title('Segmented image Epi Sequence')
            pic_count+=1
            plt.subplot(11, 2, pic_count); plt.imshow(img_sa_epi_ED[:,:,i], cmap='gray'); plt.title('Segmented image Epi Sequence')
            pic_count+=1
          
def load_t_nako_data(seg=False):
    if seg:
        i = 4
        for id in err_id_nako_lbnf[i:i+1]:
            patient_id = id  # first data point
            seg_file_path = "/mnt/qdata/rawdata/NAKO_706/NAKO_706_MRT/processed/Cine-SSFP-SAX/seg/"
            img_path = os.path.join(seg_file_path, patient_id)
            img_sa_ED = nib.load(os.path.join(img_path, "sa_ED.nii.gz"))  # raw image: 256 x 256 x 12
            img_sa_ES = nib.load(os.path.join(img_path, "sa_ES.nii.gz"))  # raw image: 256 x 256 x 12
            img_sa_seg_ED = nib.load(os.path.join(img_path, "seg_sa_ED.nii.gz"))  # 256 x 256 x 12
            img_sa_seg_ES = nib.load(os.path.join(img_path, "seg_sa_ES.nii.gz"))  # 256 x 256 x 12
            img_sa_ED_shape = img_sa_ED.shape
            img_sa_ES_shape = img_sa_ES.shape
            img_sa_seg_ED_shape = img_sa_seg_ED.shape
            img_sa_seg_ES_shape = img_sa_seg_ES.shape
            # img_sa_seg = nib.load(os.path.join(img_path, "seg_sa.nii.gz"))  # 256 x 256 x 12 x 25
            
            # image data values
            img_sa_ED_data = img_sa_ED.get_fdata()
            raw_zooms = img_sa_ED.header.get_zooms()
            img_sa_ES_data = img_sa_ES.get_fdata()
            img_sa_seg_ED_data = img_sa_seg_ED.get_fdata()
            seg_zooms = img_sa_seg_ED.header.get_zooms()
            img_sa_seg_ES_data = img_sa_seg_ES.get_fdata()
                    
            # plot images
            pic_count = 1
            for i in range(0, img_sa_ES.shape[-1]):
                plt.figure(figsize=(50,50))
                plt.subplot(img_sa_ES.shape[-1], 4, pic_count); plt.imshow(img_sa_ED_data[:,:,i], cmap='gray'); plt.title('Raw image ED')
                pic_count+=1
                plt.subplot(img_sa_ES.shape[-1], 4, pic_count); plt.imshow(img_sa_ES_data[:,:,i], cmap='gray'); plt.title('Raw image ES')
                pic_count+=1
                plt.subplot(img_sa_ES.shape[-1], 4, pic_count); plt.imshow(img_sa_seg_ED_data[:,:,i], cmap='gray'); plt.title('Segmented image ED')
                pic_count+=1
                plt.subplot(img_sa_ES.shape[-1], 4, pic_count); plt.imshow(img_sa_seg_ES_data[:,:,i], cmap='gray'); plt.title('Segmented image ES')
                pic_count+=1
                plt.show()    
        
    else:
        patient_id = "100000_Cine-SSFP-SAX_sa.nii.gz"  # first data point
        # seg_file_path = "/mnt/qdata/rawdata/UKBIOBANK/ukbdata_70k/sa_heart/processed/seg/"
        raw_file_path = "/mnt/qdata/rawdata/NAKO_706/NAKO_706_MRT/processed/Cine-SSFP-SAX/seg/100000_Cine-SSFP-SAX/seg_sa.nii.gz"
        img_path = os.path.join(raw_file_path)
        ED = 1
        ES = 9
        
        img_sa = nib.load(img_path) # 256 x 256 x 12 x 25
        # print(img_sa.header)
        img_sa_data = img_sa.get_fdata()
        tf = ED
        tf_name = "ED"
        img_name1 = os.path.join(os.path.curdir, f"data/plots/seg_nako_{tf_name}4.png")
        img_name2 = os.path.join(os.path.curdir, f"data/plots/seg_nako_{tf_name}6.png")
        img_name3 = os.path.join(os.path.curdir, f"data/plots/seg_nako_{tf_name}7.png")
        img_name4 = os.path.join(os.path.curdir, f"data/plots/seg_nako_{tf_name}8.png")
        img_name5 = os.path.join(os.path.curdir, f"data/plots/seg_nako_{tf_name}9.png")
        # img_sa_shape = img_sa.shape
        plt.imshow(img_sa_data[:, :, 4, tf], cmap='viridis')
        plt.savefig(img_name1)
        plt.close()
        plt.imshow(img_sa_data[:, :, 6, tf], cmap='viridis')
        plt.savefig(img_name2)
        plt.close()
        plt.imshow(img_sa_data[:, :, 7, tf], cmap='viridis')
        plt.savefig(img_name3)
        plt.close()
        plt.imshow(img_sa_data[:, :, 8, tf], cmap='viridis')
        plt.savefig(img_name4)
        plt.close()
        plt.imshow(img_sa_data[:, :, 9, tf], cmap='viridis')
        plt.savefig(img_name5)
        plt.close()
        
        # # plot images
        # for i in range(0, img_sa.shape[-1]):
        #     plt.figure(figsize=(5,5))
        #     plt.imshow(img_sa_data[:,:,6,i], cmap='gray')
        #     plt.title('Raw image SA')
        #     plt.show()

def load_t_ukbb_data():
    seg = False
    patient_id = "1000029_2_sa.nii.gz"  # first data point
    # seg_file_path = "/mnt/qdata/rawdata/UKBIOBANK/ukbdata_70k/sa_heart/processed/seg/"
    raw_file_path = "/mnt/qdata/rawdata/UKBIOBANK/ukbdata_70k/sa_heart/raw/"
    img_path = os.path.join(raw_file_path, patient_id)
    # img_path = "/mnt/qdata/rawdata/UKBIOBANK/ukbdata_70k/sa_heart/processed/seg/1000029_2/seg_sa.nii.gz"
    if seg:
        img_sa_ED = nib.load(os.path.join(img_path, "sa_ED.nii.gz"))  # 210 x 208 x 11
        img_sa_ES = nib.load(os.path.join(img_path, "sa_ES.nii.gz"))  # 210 x 208 x 11
        img_sa_seg_ED = nib.load(os.path.join(img_path, "seg_sa_ED.nii.gz"))  # # 210 x 208 x 11
        img_sa_seg_ES = nib.load(os.path.join(img_path, "seg_sa_ES.nii.gz"))  # 210 x 208 x 11
        img_sa_seg = nib.load(os.path.join(img_path, "seg_sa.nii.gz"))  # 210 x 208 x 11 x 50
        
        img_sa_ED_shape = img_sa_ED.shape
        img_sa_ES_shape = img_sa_ES.shape
        img_sa_seg_ED_shape = img_sa_seg_ED.shape
        img_sa_seg_ES_shape = img_sa_seg_ES.shape
        
        # image data values
        img_sa_ED_data = img_sa_ED.get_fdata()
        img_sa_ES_data = img_sa_ES.get_fdata()
        img_sa_seg_ED_data = img_sa_seg_ED.get_fdata()
        img_sa_seg_ES_data = img_sa_seg_ES.get_fdata()
    
    
        # plot images
        pic_count = 1
        for i in range(0, img_sa_ES.shape[-1]):
            plt.figure(figsize=(50,50))
            plt.subplot(img_sa_ES.shape[-1], 4, pic_count); plt.imshow(img_sa_ED_data[:,:,i], cmap='gray'); plt.title('Raw image ED')
            pic_count+=1
            plt.subplot(img_sa_ES.shape[-1], 4, pic_count); plt.imshow(img_sa_ES_data[:,:,i], cmap='gray'); plt.title('Raw image ES')
            pic_count+=1
            plt.subplot(img_sa_ES.shape[-1], 4, pic_count); plt.imshow(img_sa_seg_ED_data[:,:,i], cmap='gray'); plt.title('Segmented image ED')
            pic_count+=1
            plt.subplot(img_sa_ES.shape[-1], 4, pic_count); plt.imshow(img_sa_seg_ES_data[:,:,i], cmap='gray'); plt.title('Segmented image ES')
            pic_count+=1
            plt.show()    
            
    else:
        img_sa = nib.load(img_path) # 210 x 208 x 11 x 50
        img_sa_data = img_sa.get_fdata()
        img_sa_shape = img_sa.shape
        print(img_sa.header)
        
        # # plot images
        # for i in range(0, img_sa.shape[-1]):
        #     plt.figure(figsize=(5,5))
        #     plt.imshow(img_sa_data[:,:,6,i], cmap='gray')
        #     plt.title('Raw image SA')
        #     plt.show()    

def convert_and_compare_nii_to_nrrd_format(nii_file_path):
    # Read the NIfTI file (.nii or .nii.gz)
    if 'nako' in nii_file_path.lower():
        patient_id = "100000_Cine-SSFP-SAX"
        img_path = os.path.join(nii_file_path, patient_id)
        nii_img_ED = sitk.ReadImage(os.path.join(img_path, "seg_sa_ED.nii.gz"))  # 256 x 256 x12

        # Save as NRRD
        sitk.WriteImage(nii_img_ED, '100000_Cine-SSFP-SAX.nrrd')
        
        # reconvert 
        nrrd_img_ED = sitk.ReadImage("100000_Cine-SSFP-SAX.nrrd")
        sitk.WriteImage(nrrd_img_ED, '100000_Cine-SSFP-SAX_new.nii.gz')
        
        nii_img_ED_new = nib.load('100000_Cine-SSFP-SAX_new.nii.gz')  # 256 x 256 x 12
        nii_img_ED_org = nib.load(os.path.join(img_path, "seg_sa_ED.nii.gz"))
        
        compare_nifti_images(os.path.join(img_path, "seg_sa_ED.nii.gz"), '100000_Cine-SSFP-SAX_new.nii.gz')
        
        # plot images
        pic_count = 1
        for i in range(0, 12):
            plt.figure(figsize=(50,50))
            plt.subplot(12, 2, pic_count); plt.imshow(nii_img_ED_org.get_fdata()[:,:,i], cmap='gray'); plt.title('Original Image ED')
            pic_count+=1
            plt.subplot(12, 2, pic_count); plt.imshow(nii_img_ED_new.get_fdata()[:,:,i], cmap='gray'); plt.title('Re-Converted Image ED')
            pic_count+=1
            
def convert_nii_to_nrrd_format(nii_file_path):
     # Read the NIfTI file (.nii or .nii.gz)
    if 'nako' in nii_file_path.lower():
        patient_id = "100000_Cine-SSFP-SAX"
        img_path = os.path.join(nii_file_path, patient_id)
        nii_img_ED = sitk.ReadImage(os.path.join(img_path, "seg_sa_ED.nii.gz"))  # 256 x 256 x12

        # Save as NRRD format
        sitk.WriteImage(nii_img_ED, '100000_Cine-SSFP-SAX.nrrd')
        
def compare_nifti_images(file1, file2):
    # Load the NIfTI files
    img1 = nib.load(file1)
    img2 = nib.load(file2)
    
    # Get data arrays
    data1 = img1.get_fdata()
    data2 = img2.get_fdata()
    
    # Compare shapes
    if data1.shape != data2.shape:
        print(f"Shape mismatch: {data1.shape} vs {data2.shape}\n\n")
        # return
    
    # Compare voxel dimensions (affine transforms)
    affine1 = img1.affine
    affine2 = img2.affine
    if not np.allclose(affine1, affine2):
        print("Affine matrices differ:\n\n")
        print("File 1 affine:\n\n")
        print(affine1)
        print("File 2 affine:\n\n")
        print(affine2)
        # return
    
    # Compare data values
    if not np.allclose(data1, data2):
        print("Data mismatch detected!\n\n")
        # Optionally calculate differences
        diff = np.abs(data1 - data2)
        print(f"Max difference: {np.max(diff)}")
        print(f"Mean difference: {np.mean(diff)}")
    else:
        print("\n\nThe images are identical [Data Values].\n\n")

    # Compare headers (optional)
    header1 = img1.header
    header2 = img2.header
    if header1 != header2:
        print("Headers differ.\n\n")
        print("Header 1:\n\n")
        print(header1)
        print("Header 2:\n\n")
        print(header2)
    else:
        print("Headers are identical [Header Values].\n\n")

def extract_error_ids(file_path, text_check):
    error_ids = []
    with open(file_path, 'r') as file:
        lines = file.readlines()
        for line in lines:
            if "Patient" in line and text_check in line:
                line = line.replace(">>", "**").replace(";", "**")
                patient_id = line.split("**")[1].strip()
                error_ids.append(patient_id)
    
    print(error_ids)
    
if __name__ == '__main__':
    # load_t_nako_data(NAKO_FILE_PATH)
    # load_nii_data_ank()
    load_t_nako_data()
    # load_t_ukbb_data()
    # load_aya_data()
    # load_t_cine_2d_data(False)
    # convert_nii_to_nrrd_format(NAKO_FILE_PATH)
    
    # extract_error_ids(nako_error_file_path, "nothing is segmented") # for orthonomal issues
    # ukb_img = nib.load("/mnt/qdata/rawdata/UKBIOBANK/ukbdata_70k/sa_heart/processed/seg/1000029_2/seg_sa.nii.gz")
    # plt.figure(figsize=(5,5))
    # plt.imshow(img_sa_data[:,:,6,i], cmap='gray')
    # plt.show() 