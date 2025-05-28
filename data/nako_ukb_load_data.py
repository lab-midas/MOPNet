import dicom2nifti
import dicom2nifti.settings
import SimpleITK as sitk
from zipfile import ZipFile
import nibabel as nib
from pathlib import Path
from data.biobank_utils import *
import tempfile
import os
import csv
import dateutil.parser
import pandas as pd
import shutil
import sys
import argparse

def unzip(zip_file, output_dir):
    """Unzips a zip file to a temporary dicom directory in the outputdir

    Args:
        zip_file (str/Path): zip file to extract
        output_dir (str/Path): destination
    """

    with ZipFile(str(zip_file), 'r') as zipObj:
        zipObj.extractall(str(output_dir))

def get_dcm_names(dicom_dir):
    """Returns the path/names of all DICOM files in a folder as strings

    Args:
        dicom_dir (str/Path) : dicom directory

    Returns:
        list with dicom files
    """

    reader = sitk.ImageSeriesReader()
    dicom_names = reader.GetGDCMSeriesFileNames(str(dicom_dir))

    return dicom_names

def conv_dicom_nii(dicom_dir, nifti_dir):
    """Convert dicom directory to nifti file.
    Replaces DICOM files in a specified directory by .nii.gz files;
    initial DICOM files are deleted.

    Args:
        dicom_dir (str/Path): dicom directory
    """
    dicom2nifti.settings.disable_validate_slice_increment()
    dicom2nifti.convert_directory(str(dicom_dir), str(nifti_dir))
    dicom_files = get_dcm_names(dicom_dir)

def nii_zipped_sa_heart_ukb(zip_file, output_dir=None,
                       add_id=False,
                       csv='',
                       verbose=False):
        """Convert zipped sequences to nifti.

        Converts zipped UKB DICOM data stored in a sequence folder
        to .nii files in a defined output folder

        Args:
            zip_file (str/Path): zip file to extract
            output_dir (str/Path): output directory for nifti files
            add_id (bool): add subject id (parsed from zip filename) as praefix
            single_dir (bool): save nifti files in a single directory (no subdirs)
            verbose (bool): activate prints
        """

        f = Path(zip_file)

        # create temp directory
        tmp = tempfile.TemporaryDirectory()
        # get subject id
        subj_id = re.match('.*([0-9]{7}).*', f.name).group(1)
        run_id = f.name.split('_')[2]

        if output_dir is not None:
            output_dir = Path(output_dir)
            output_dir.joinpath('raw').mkdir(exist_ok=True)
            output_dir.joinpath('processed').mkdir(exist_ok=True)
            if output_dir.joinpath('raw', subj_id + '_' + run_id + '_sa.nii.gz').exists():
                print(f'{subj_id} already converted', file=sys.stdout)
                return

        if verbose:
            print('unzipping: ', f)

        # unzip to temp directory
        try:
            unzip(f, tmp.name)
        except:
            print(f'zip error {subj_id}', file=sys.stderr)
            return

        if verbose:
            print('converting ... ')

        # create folder with subject id
        #dest_dir = output_dir.joinpath(subj_id)
        #dest_dir.mkdir(exist_ok=True)

        dicom_dir = tmp.name

        if os.path.exists(os.path.join(dicom_dir, 'manifest.cvs')):
            os.system('cp {0} {1}'.format(os.path.join(dicom_dir, 'manifest.cvs'),
                                          os.path.join(dicom_dir, 'manifest.csv')))
        process_manifest(os.path.join(dicom_dir, 'manifest.csv'),
                         os.path.join(dicom_dir, 'manifest2.csv'))
        df2 = pd.read_csv(os.path.join(dicom_dir, 'manifest2.csv'), error_bad_lines=False)

        # Patient ID and acquisition date
        pid = df2.at[0, 'patientid']
        date = dateutil.parser.parse(df2.at[0, 'date'][:11]).date().isoformat()

        # Organise the dicom files
        # Group the files into subdirectories for each imaging series
        for series_name, series_df in df2.groupby('series discription'):
            series_dir = os.path.join(dicom_dir, series_name)
            if not os.path.exists(series_dir):
                os.mkdir(series_dir)
            series_files = [os.path.join(dicom_dir, x) for x in series_df['filename']]
            os.system('mv {0} {1}'.format(' '.join(series_files), series_dir))

        # Convert dicom files and annotations into nifti images
        dset = Biobank_Dataset(dicom_dir)
        dset.read_dicom_images()
        Path(tmp.name).joinpath('nifti').mkdir(exist_ok=True)
        dset.convert_dicom_to_nifti(os.path.join(tmp.name, 'nifti'))

        try:
            # get corresponding nifti
            img = nib.load(os.path.join(tmp.name, 'nifti', 'sa.nii.gz'))
            if output_dir is not None:
                shutil.move(os.path.join(tmp.name, 'nifti', 'sa.nii.gz'), output_dir.joinpath('raw', subj_id + '_' + run_id + '_sa.nii.gz'))

        except:
            img = None
            print(f'conversion error {subj_id}', file=sys.stderr)

        finally:
            # delete tmp directory
            tmp.cleanup()

        return img

def nii_zipped_sa_heart_nako(zip_file, output_dir=None, add_id=False, csv='', verbose=False):
    """Convert zipped sequences to nifti.

    Converts zipped NAKO DICOM data stored in a sequence folder
    (e.g.'/mnt/data/rawdata/NAKO_195/NAKO-195_MRT-Dateien/3D_GRE_TRA_W')
    to .nii files in a defined output folder
    (such as '/mnt/data/rawdata/NAKO_195_nii/NAKO-195_MRT-Dateien/3D_GRE_TRA_W')

    Args:
        zip_file (str/Path): zip file to extract
        output_dir (str/Path): output directory for nifti files
        add_id (bool): add subject id (parsed from zip filename) as praefix
        single_dir (bool): save nifti files in a single directory (no subdirs)
        verbose (bool): activate prints
    """

    f = Path(zip_file)
    run_id = f.name.split('_')[2].split('.')[0]
    subj_id = re.match('.*([0-9]{6}).*', f.name).group(1)

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.joinpath('raw').mkdir(exist_ok=True)
        output_dir.joinpath('processed').mkdir(exist_ok=True)
        if output_dir.joinpath('raw', subj_id + '_' + run_id + '_sa.nii.gz').exists():
            print(f'{subj_id} already converted', file=sys.stdout)
            return

    # create temp directory
    tmp = tempfile.TemporaryDirectory()

    if verbose:
        print('unzipping: ', f)

    # unzip to temp directory
    try:
        unzip(f, tmp.name)
    except:
        print(f'zip error {subj_id}', file=sys.stderr)
        return

    dicom_dir = next(Path(tmp.name).glob('*'))
    dicom_dir = next(dicom_dir.glob('*'))

    # Convert dicom files and annotations into nifti images
    img = None
    try:
        dset = NAKO_Biobank_Dataset_Cardiac_CINE_SA(dicom_dir)
        dset.read_dicom_images()
        Path(tmp.name).joinpath('nii').mkdir(exist_ok=True)
        dset.convert_dicom_to_nifti(os.path.join(tmp.name, 'nii'))

        img = nib.load(os.path.join(tmp.name, 'nii', 'sa.nii.gz'))
        # get corresponding nifti
        if output_dir is not None:
            shutil.move(os.path.join(tmp.name, 'nii', 'sa.nii.gz'), output_dir.joinpath('raw', subj_id + '_' + run_id + '_sa.nii.gz'))

    except Exception as e:
        print(f'conversion error {subj_id}', file=sys.stderr)

    finally:
        # delete tmp directory
        tmp.cleanup()

    return img


if __name__ == '__main__':
    """
    python nako_ukb_load_data.py '/path/to/zip_dir' (--out '/path/to/output_dir') (--nako) (-v)
    """

    parser = argparse.ArgumentParser(description='Convert dicom zip file into numpy or nifti file (if --out is provided).')
    parser.add_argument('zip_file', help='Path to the zipped file.')
    parser.add_argument('--out', help='Output directory to store niftis.', default=None)
    parser.add_argument('--nako', action='store_true',
                        help='NAKO database')
    parser.add_argument('-id', action='store_true',
                        help='Add subject id to nifti file name')
    parser.add_argument('--study', type=str, help='Study sequence to be converted', default='heart')
    parser.add_argument('--csv', type=str, help='Dump DICOM header as CSV file to specified path (str)', default='')
    parser.add_argument('-v', '--verbose', action='store_true')
    parser.add_argument('-s', '--singledir', action='store_true',
                        help='Store all nifti files in one directory (no sub-dirs).')
    args = parser.parse_args()

    zip_file = Path(args.zip_file)

    def process_file(f):
        if args.nako:
            if args.study == 'sa_heart':
                return nii_zipped_sa_heart_nako(f, args.out, args.id, args.csv, args.verbose)
        else:
            if args.study == 'sa_heart':
                return nii_zipped_sa_heart_ukb(f, args.out, True, args.csv, args.verbose)


    img = process_file(zip_file)
    # /mnt/qdata/rawdata/NAKO_706/NAKO_706_MRT/Cine-SSFP-SAX/100000_30_Cine-SSFP-SAX.zip --nako --out data/ --study sa_heart -v -id