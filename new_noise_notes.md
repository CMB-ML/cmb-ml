## Step 1: Create the new dataset and symlinks

On **cs83810**, from the console, define the source and destination:

```bash
cd /data/jim/CMB_Data/Datasets

SRC="$PWD/I_512_1850_UnifWMAP_Wide"
DST="$PWD/I_512_1850_UnifWMAP_Wide_v2_NoiseUnfiltered"
```

Create the new dataset directory and its working directory:

```bash
mkdir -p "$DST/Simulation_Working"
```

Create the two top-level symlinks:

```bash
ln -sT "$SRC/NoiseModel" "$DST/NoiseModel"
ln -sT "$SRC/Simulation_Mask" "$DST/Simulation_Mask"
```

Create the five working-directory symlinks:

```bash
for dir in \
    Simulation_B_NoiseCache \
    Simulation_C_Configs \
    Simulation_CMB_Power_Spectra \
    Simulation_D_Sky_Emission \
    Simulation_F2_PySMForegroundPrep
do
    ln -sT "$SRC/Simulation_Working/$dir" \
           "$DST/Simulation_Working/$dir"
done
```

The `-T` option prevents `ln` from accidentally creating a link inside an existing destination directory. We are also deliberately not using `-f`, so existing files and links will not be replaced.

## Step 2: Verify the structure

```bash
cd "$DST"
find . -maxdepth 2 -printf '%y %p -> %l\n' | sort
```

Check for broken symlinks:

```bash
find . -xtype l
```

The first command should show seven symlinks and two real directories. The second should return nothing.

