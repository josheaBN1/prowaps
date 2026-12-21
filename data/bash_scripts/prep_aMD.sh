#!/bin/bash


function presim_prep(){
	local pdb_inf=$1
	local repeats=1
	local duration_ns=20

	module load amber/20.13/21.12
	
	cp -r ~/programs/My_Functions/Molecular_Dynamics/presim/* .
	: > submit_list_all.txt # Makes a new empty file with the name "submit_list_all.txt"

	# Get pep_end, the residue ID of the last peptide residue
	local lastline=$(awk '/TER/{print prev} {prev=$0}' $pdb_inf) # Get the previous line from TER
	local pro_end=$(echo $lastline | awk '{print $5}')
	
	### MODIFICATIONS TO SIMULATION FILES THAT ALL SIMULATIONS WILL USE
	### MD INPUT FILES
	sed -i "s/END/$pro_end/g" *.in # Replace "END" with the last residue of the peptide (i.e. the last residue of the entire ensemble) for the restraint masks 
	local nsteps=$((duration_ns*500000))
	sed -i "s/NSTEPS/$nsteps/g" mdeqrstr.in # Set the number of steps for the production run
	
	#mkdir sim_"$duration_ns"ns_$i
	echo "$PWD"/sub_rigMD.sh >> submit_list_all.txt # Make a file with all the submit jobs made by this script

}

function amd_prep()
{
    #local mdinfo_inf
    #local amdinfo_ouf
	
	cp -r ~/programs/My_Functions/Molecular_Dynamics/amd/* .

	: > submit_list_all.txt

	mdinfo_inf=../presim/mdinfo
	
	# Extract Etot
	etot=$(grep "Etot" "$mdinfo_inf" | awk '{print $3}')
	
	# Extract DIHED
	dihed=$(grep "DIHED" "$mdinfo_inf" | awk '{print $9}')
	
	# Get pep_end, the residue ID of the last peptide residue
	pdb_ssol=$(l ../parameterisation/*p4a.pdb)
	pep_end=$(grep TER -F $pdb_ssol | awk '{print $5}')
	
	# Get number of atoms in system
	pdb_csol=$(l ../parameterisation/*t3p.pdb)
	atoms=$(grep ATOM $pdb_csol | tail -1 | awk '{print $2}')

	echo "etot: $etot"
	echo "dihed: $dihed"
	echo "pep_end: $pep_end"
	echo "atoms: $atoms"

	# Calculate the input parameters for amd using bc for floating-point arithmetic
	HP=$(echo "scale=2; (0.16 * $atoms) + $etot" | bc)
	AP=$(echo "scale=2; 0.16 * $atoms" | bc)
	HD=$(echo "scale=2; (4 * $pep_end) + $dihed" | bc)
	AD=$(echo "scale=2; (4 * $pep_end) * 0.2" | bc)

	# Print the results
	echo "HP: $HP"
	echo "AP: $AP"
	echo "HD: $HD"
	echo "AD: $AD"

	# Edit input file
	sed -i "s/HP/$HP/g" amdeqrstr.in
	sed -i "s/AP/$AP/g" amdeqrstr.in
	sed -i "s/HD/$HD/g" amdeqrstr.in
	sed -i "s/AD/$AD/g" amdeqrstr.in

	echo "$PWD"/amdrun.sh >> submit_list_all.txt # Make a file with all the submit jobs made by this script


	
}


function submit_amd() {
	local protein_name=$1
	local job_days="${4:-2}" # Choose the days that the job should run for
	local gpu_types="${5:-rtx4090|rtxa5000}" # Choose which GPUs should be used
	sub_list=submit_list_all.txt
	local pdb_inf=$2 # path from the presim directory

	mkdir presim
	cd presim
	
	### This script REQUIRES parameterisation to be performed beforehand, with t3p.pdb, .prmtop, and .rst files generated

	# Generate files for presim
	cp ../parameterisation/*t3p.pdb .
	presim_prep *t3p.pdb
	
	# Generate job script for presim
	jobname="${protein_name}_presim_$(date +%Y%m%d%H%M%S)"
	cp ~/programs/My_Functions/Molecular_Dynamics/submit.job "submit_$jobname.job"
	sed -i "s/NAME/$jobname/g" submit_$jobname.job # Modify the job name to the working $name
	sed -i "s/SUB_LIST/$sub_list/g" submit_$jobname.job 
	sed -i "s/GPU_TYPES/$gpu_types/g" submit_$jobname.job 
	sed -i "s/JOB_DAYS/$job_days/g" submit_$jobname.job 

	# Submit the presim job script, waiting to continue this script until the job is completed 
	sbatch --wait submit_$jobname.job
	
	cd ..
	mkdir amd
	cd amd
	
	# Generate the amd simulation files from template and information in ../presim
	amd_prep

		
	# Generate job script for amd
	jobname="${protein_name}_amd_$(date +%Y%m%d%H%M%S)"
	cp ~/programs/My_Functions/Molecular_Dynamics/submit.job "submit_$jobname.job"
	sed -i "s/NAME/$jobname/g" submit_$jobname.job # Modify the job name to the working $name
	sed -i "s/SUB_LIST/$sub_list/g" submit_$jobname.job 
	sed -i "s/GPU_TYPES/$gpu_types/g" submit_$jobname.job 
	sed -i "s/JOB_DAYS/$job_days/g" submit_$jobname.job 

	# Submit the amd job script
	node=sbatch submit_$jobname.job

	cd ..

	
}

