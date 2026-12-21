#!/bin/bash


function strip_combine_rmsd_cpep() {
	### STRIP WATERS, COMBINE TRAJECTORIES, RUN LIG-LIG AND LIG-REC RMSDS

	# Get last residue number of receptor
	recter=$(grep TER -F receptor.pdb)
	recter_array=($recter)
	reclen=${recter_array[-1]}

	rec_start=1
	rec_end=$reclen
	lig_start=$((reclen+1))

	cp -r /external/workflows/Analysis/rmsds_cpep_cpptraj .

	# Edit cpptraj.in file
	pep_dir=$(find peptides_* -type d)
	for path in ${pep_dir}/*
	do
		# Make directory and populate
		file="${path##*/}" # get rid of the content before the /
		cpep="${file%.*}" # get rid of the content after the .
		echo $cpep
		cd $cpep 

		cp -r ../rmsds_cpep_cpptraj rmsds_cpep_combi_cpptraj
		# Remove indi files
		rm rmsds_cpep_indi_cpptraj/*indi.in


		# Generate receptor.prmtop and ligand.prmtop
		tleap -f ../rmsds_cpep_cpptraj/tleap_ligrec_topcoord.in
		
		# Get lig_end, the residue ID of the last ligand residue
		ligter=$(grep TER -F cpep.pdb)
		ligter_array=($ligter)
		liglen=${ligter_array[-1]}
		lig_end=$((rec_end+liglen))

		### EDIT the cpptraj.in file to be appropriate to the peptide and copy them to the directory
		echo "editing template files"
		# Put the start and end residues
		sed -i "s/LIG_RES/"$lig_start"-"$lig_end"/g" rmsds_cpep_cpptraj/lig-lig_rmsd_combi.in
		sed -i "s/LIG_RES/"$lig_start"-"$lig_end"/g" rmsds_cpep_cpptraj/lig-rec_rmsd_combi.in
		sed -i "s/REC_RES/"$rec_start"-"$rec_end"/g" rmsds_cpep_cpptraj/lig-rec_rmsd_combi.in
		# Remove the template trajin line
		sed -i '/SIM/d' rmsds_cpep_cpptraj/combine_trajectories.in
		
		counter=1
		for sim in sim*
		do
			# Strip waters from each simulation
			echo $sim
			echo "Strip waters from $sim"
			cd $sim
			cpptraj ../rmsds_cpep_cpptraj/strip.in
			cp nowater.system_wb.prmtop ../. # Get the stripped topology (this is repreated 3 times but doesn't matter)
			# Write the line for combine_trajectories.in
			sed -i  "${counter}a trajin ${sim}/nowater.md.nc" ../rmsds_cpep_cpptraj/combine_trajectories.in
			cd ..
			((counter++))
		done
		# Combine stripped simulations
		echo "Combine stripped simulations"
		cpptraj rmsds_cpep_cpptraj/combine_trajectories.in

		# Run lig-lig and lig-rec RMSD
		echo "Run lig-lig and lig-rec RMSD"
		cpptraj rmsds_cpep_cpptraj/lig-lig_rmsd_combi.in
		cpptraj rmsds_cpep_cpptraj/lig-rec_rmsd_cimbi.in

		cd ..
	done

}


function strip_rmsd_cpep() {
	### STRIP WATERS, RUN LIG-LIG AND LIG-REC RMSDS

	# Get last residue number of receptor
	recter=$(grep TER -F receptor.pdb)
	recter_array=($recter)
	reclen=${recter_array[-1]}

	rec_start=1
	rec_end=$reclen
	lig_start=$((reclen+1))

	cp -r /external/workflows/Analysis/rmsds_cpep_cpptraj .

	# Edit cpptraj.in file
	pep_dir=$(find peptides_* -type d)
	for path in ${pep_dir}/*
	do
		# Make directory and populate
		file="${path##*/}" # get rid of the content before the /
		cpep="${file%.*}" # get rid of the content after the .
		echo $cpep
		cd $cpep 

		cp -r ../rmsds_cpep_cpptraj ./rmsds_cpep_indi_cpptraj
		# Remove combi files
		rm rmsds_cpep_indi_cpptraj/combine_trajectories.in
		rm rmsds_cpep_indi_cpptraj/*combi.in

		# Generate receptor.prmtop and ligand.prmtop
		tleap -f ../rmsds_cpep_indi_cpptraj/tleap_ligrec_topcoord.in
		
		# Get lig_end, the residue ID of the last ligand residue
		ligter=$(grep TER -F cpep.pdb)
		ligter_array=($ligter)
		liglen=${ligter_array[-1]}
		lig_end=$((rec_end+liglen))

		### EDIT the cpptraj.in file to be appropriate to the peptide and copy them to the directory
		echo "editing template files"
		# Put the start and end residues
		sed -i "s/LIG_RES/"$lig_start"-"$lig_end"/g" rmsds_cpep_indi_cpptraj/lig-lig_rmsd_indi.in
		sed -i "s/LIG_RES/"$lig_start"-"$lig_end"/g" rmsds_cpep_indi_cpptraj/lig-rec_rmsd_indi.in
		sed -i "s/REC_RES/"$rec_start"-"$rec_end"/g" rmsds_cpep_indi_cpptraj/lig-rec_rmsd_indi.in
		
		for sim in sim*
		do
			# Strip waters from each simulation
			echo $sim
			echo "Strip waters from $sim"
			cd $sim
			cpptraj ../rmsds_cpep_indi_cpptraj/strip.in
			cp nowater.system_wb.prmtop ../. # Get the stripped topology (this is repreated 3 times but doesn't matter)
			# Run lig-lig and lig-rec RMSD
			echo "Run lig-lig and lig-rec RMSD"
			cpptraj ../rmsds_cpep_indi_cpptraj/lig-lig_rmsd_indi.in
			cpptraj ../rmsds_cpep_indi_cpptraj/lig-rec_rmsd_indi.in
			
			cd ..
		done
		cd ..

	done

}


function strip_rmsd() {

	cp -r /external/workflows/Analysis/rmsd_cpptraj .

	for path in pdbs_to_simulate/*
	do
		# Make directory and populate
		file="${path##*/}" # get rid of the content before the /
		protein="${file%.*}" # get rid of the content after the .
		echo $protein
		mkdir $protein
		cd $protein 
		
		# Get pro_ter, the residue ID of the last protein residue
		pro_ter=$(grep TER -F $protein.pdb)
		pro_ter_array=($pro_ter)
		pro_end=${pro_ter_array[-1]}

		# Copy rmsd code from the master to this protein's directory and edit the rmsd.in file appropriately
		echo "editing template files"
		cp -r ../rmsd_cpptraj ./rmsd_cpptraj_$protein
		# Put the start and end residues
		sed -i "s/PRO_TER/"$pro_end"/g" rmsd_cpptraj_$protein/rmsd.in
		
		for sim in sim*
		do
			# Strip waters from each simulation
			echo "Strip waters from $sim"
			cd $sim
			cpptraj ../rmsd_cpptraj_$protein/strip.in # Generates water-less trajectory (nowater.md.nd) and water-less topology (nowater.system_wb.prmtop)
			cp nowater.system_wb.prmtop ../. # I DONT THINK I NEED THIS LINE, TRYING WITHOUT IT. Store water-less topology upstairs (this is repreated 3 times but doesn't matter)
			echo "Calculate RMSD for $sim"
			cpptraj ../rmsd_cpptraj_$protein/rmsd.in
			
			cd ..
		done
		cd ..
	done
		
}


function mmgbsa() {
	# mmgbsa setup

	# Decide how many nanoseconds of the end you want to take
	# Edit this section to your needs (timestep per frame and length of simulation in nanoseconds)
	# Here I take the last 50 ns
	frame_start=12500
	frame_end=15000

	# Get last residue number of receptor
	recter=$(grep TER -F receptor.pdb)
	recter_array=($recter)
	reclen=${recter_array[-1]}

	rec_start=1
	rec_end=$reclen
	lig_start=$((reclen+1))

	for file in peptides_all/*
	do
		cpep=${file:13:-4}
		echo $cpep
		cd $cpep

		# Generate receptor.prmtop and ligand.prmtop
		#tleap -f ../mmgbsa_template/tleap_ligrec.in

		# Get lig_end, the residue ID of the last ligand residue
		ligter=$(grep TER -F cpep.pdb)
		ligter_array=($ligter)
		liglen=${ligter_array[-1]}
		lig_end=$((rec_end+liglen))
		for sim in 1 2 3
		do
			# Copy the template files
			echo "making mmgbsa directory for sim $sim" 
			mkdir sim_300ns_$sim/mmgbsa
			cd sim_300ns_$sim/mmgbsa
			cp ../../../mmgbsa_template/mmgbsa.in .
			cp ../../../mmgbsa_template/mmgbsa.run .
			cp ../../../mmgbsa_template/submit_mmgbsa.job .
			
			# Edit the template files
			echo "editing template files"
			sed -i "s/FRAME_START/$frame_start/g" mmgbsa.in
			sed -i "s/FRAME_END/$frame_end/g" mmgbsa.in
			sed -i "s/LIG_RES/"$lig_start"-"$lig_end"/g" mmgbsa.in
			sed -i "s/REC_RES/"$rec_start"-"$rec_end"/g" mmgbsa.in
			sed -i "s/ALL_RES/"$rec_start"-"$lig_end"/g" mmgbsa.in
			sed -i "s/LIG_RES/"$lig_start"-"$lig_end"/g" mmgbsa.run
			sed -i "s/NAME/"$cpep"_sim"$sim"/g" submit_mmgbsa.job
			
			# Run the mmgbsa
			echo "running mmgbsa"
			sbatch submit_mmgbsa.job
			
			cd ../..
			
		done
		cd ..
		
	done

}