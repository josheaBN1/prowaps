#!/bin/bash

function mutate_tleap(){
	local pdb_inf=$1
	local res_ch=$2
	local res_id=$3
	local res_in=$4
	local res_mu=$5

	mut_info="ch${res_ch}-${res_id}${res_in}${res_mu}"
	pdb_out="${pdb_inf: 0:-4}_${mut_info}"

	pdb_ouf_noch="${pdb_out}_NOSIDECH.pdb"
	pdb_ouf_tleap="${pdb_out}.pdb"

	# Determine the number of spaces to add between the second and third strings
	if [ ${#res_in} -eq 1 ]; then
		spaces="   "  # 3 spaces if the third string is 1 character
	elif [ ${#res_in} -eq 2 ]; then
		spaces="  "   # 2 spaces if the third string is 2 characters
	else
		spaces=" "    # 1 space if the third string is 3 or more characters
	fi
	
	#echo ${#spaces}
	# Combine the strings with the appropriate spacing
	if [ "$res_ch" = X ]; then # when there is no chain labelling
		s_string="${res_id}  ${spaces}${res_in}"
		echo $s_string
	else # when there is chain labelling
		s_string="${res_id} ${res_ch}${spaces}${res_in}"
	fi
		
	#echo ${s_string}
	#echo ${#s_string}
	
	sed -E "/$s_string/{/CA  ${res_id}|N   ${res_id}|C   ${res_id}|O   ${res_id}/!d}" $pdb_inf > $pdb_ouf_noch # remove all atoms except the backbone from the target residue
	sed -i "/$s_string/{s/$res_id/$res_mu/g}" $pdb_ouf_noch # rename the target residue

	#cp /external/workflows/Molecular_Dynamics/ncAAs/SCS* .
	cp /external/workflows/Molecular_Dynamics/ncAAs/SCR* .


	cp /external/workflows/Molecular_Dynamics/md_prep/tleap_mut_SCR_template.in tleap_mut_${mut_info}.in

	sed -i "s/PDB_OUF_NOSIDECH/$pdb_ouf_noch/g" tleap_mut_${mut_info}.in
	sed -i "s/PDB_OUF_TLEAP/$pdb_ouf_tleap/g" tleap_mut_${mut_info}.in
	tleap -f tleap_mut_${mut_info}.in

	rm $pdb_ouf_noch

}

function para_scs(){
	local name=$1
	local pdb_inf=$2

	local ouf=${pdb_inf: :0-4}

	cp /external/workflows/Molecular_Dynamics/ncAAs/SCS* .
	cp /external/workflows/Molecular_Dynamics/md_prep/tleap_scs_salts_template.in tleap_scs_salts_${name}.in

	sed -i "s/PDB_TLEAP/$pdb_inf/g" tleap_scs_salts_${name}.in
	sed -i "s/PDB_OUT/$ouf/g" tleap_scs_salts_${name}.in
	tleap -f tleap_scs_salts_${name}.in

}

function prep_dis(){
	local repeats=$1
	local duration_ns=$2
	local anion="${3:-Na+}"
	local cation="${4:-Cl-}"
	local wat_box_type="${5:-oct}"
	local wat_box_size="${6:-10.0}"
	
	module load ambertools/25.10
	
	# Get last residue number of receptor
	local recter=$(grep TER -F receptor.pdb)
	local recter_array=($recter)
	local reclen=${recter_array[-1]}
	# Get pep_start, the residue ID of the first peptide residue
	local pep_start=$((reclen+1))
	cp -r ~/programs/My_Functions/Molecular_Dynamics/md_cyc_ini .
	: > submit_list_all.txt # Makes a new empty file with the name "submit_list_all.txt"
	for path in peptides_dis/*
	do
		# Make directory and populate
	 	local file="${path##*/}" # get rid of the content before the /
		local cpep="${file%.*}" # get rid of the content after the .
		echo "cpep is $cpep"
		mkdir $cpep
		cd $cpep 
		cp ../peptides_dis/$cpep.pdb cpep.pdb
		cp -r ../md_cyc_ini .
		sed -i '/OXT/d' cpep.pdb
		cat ../receptor.pdb cpep.pdb > system.pdb
		pdb4amber -i system.pdb -o system_clean.pdb --nohyd
		rm system_clean_*
		
		# Get pep_end, the residue ID of the last peptide residue
		local pepter=$(grep TER -F cpep.pdb)
		local pepter_array=($pepter)
		local peplen=${pepter_array[-1]}
		local pep_end=$((reclen+peplen))

		### MODIFICATIONS TO SIMULATION FILES THAT ALL SIMULATIONS WILL USE
		### TLEAP
		# Remove instructions for where to make bond between head and tail residues, this is not needed for disulphide cyclisation  
		sed -i '/START/d' md_cyc_ini/tleap_cyc.in
		# Edit the user-specified components
		sed -i "s/ANION/$anion/g" md_cyc_ini/tleap_cyc.in # default Na+
		sed -i "s/CATION/$cation/g" md_cyc_ini/tleap_cyc.in # default Cl-
		sed -i "s/WAT_BOX_TYPE/$wat_box_type/g" md_cyc_ini/tleap_cyc.in # default oct
		sed -i "s/WAT_BOX_SIZE/$wat_box_size/g" md_cyc_ini/tleap_cyc.in # default 10.0
		### MD INPUT FILES
		sed -i "s/END/$pep_end/g" md_cyc_ini/*.in # Replace "END" with the last residue of the peptide (i.e. the last residue of the entire ensemble) for the restraint masks 
		sed -i "s/RECLEN/$reclen/g" md_cyc_ini/mdeqrstr.in # Set the restraint mask on the receptor residues for the production run
		local nsteps=$((duration_ns*500000))
		sed -i "s/NSTEPS/$nsteps/g" md_cyc_ini/mdeqrstr.in # Set the number of steps for the production run
		
		### RUN tleap to generate rst and prmtop files
		tleap -f md_cyc_ini/tleap_cyc.in
		
		# Make directories for running simulations and make a list of all submission files for the simulations prepared in this script
		for ((i=1;i<=repeats;i++));
		do
			mkdir sim_"$duration_ns"ns_$i
			cp -r md_cyc_ini/sub_rigMDcyc.sh ./sim_"$duration_ns"ns_$i/ # Copy the prepared scripts to each simulation directory, so that all information for each simulation is together
			echo "$PWD"/sim_"$duration_ns"ns_$i/sub_rigMDcyc.sh >> ../submit_list_all.txt # Make a file with all the submit jobs made by this script
		done
		cd ../

	done
}


function prep_h2t(){
	local repeats=$1
	local duration_ns=$2
	local anion="${3:-Na+}"
	local cation="${4:-Cl-}"
	local wat_box_type="${5:-oct}"
	local wat_box_size="${6:-10.0}"
	
	module load ambertools/25.10
	
	# Get last residue number of receptor
	local recter=$(grep TER -F receptor.pdb)
	local recter_array=($recter)
	local reclen=${recter_array[-1]}
	# Get pep_start, the residue ID of the first peptide residue
	local pep_start=$((reclen+1))
	cp -r ~/programs/My_Functions/Molecular_Dynamics/md_cyc_ini .
	: > submit_list_all.txt # Makes a new empty file with the name "submit_list_all.txt"
	for path in peptides_h2t/*
	do
		# Make directory and populate
		local file="${path##*/}" # get rid of the content before the /
		local cpep="${file%.*}" # get rid of the content after the .
		echo $cpep
		mkdir $cpep
		cd $cpep 
		cp ../peptides_h2t/$cpep.pdb cpep.pdb
		cp -r ../md_cyc_ini .
		sed -i '/OXT/d' cpep.pdb
		cat ../receptor.pdb cpep.pdb > system.pdb
		pdb4amber -i system.pdb -o system_clean.pdb --nohyd
		rm system_clean_*
		
		# Get pep_end, the residue ID of the last peptide residue
		local pepter=$(grep TER -F cpep.pdb)
		local pepter_array=($pepter)
		local peplen=${pepter_array[-1]}
		local pep_end=$((reclen+peplen))

		### MODIFICATIONS TO SIMULATION FILES THAT ALL SIMULATIONS WILL USE
		### TLEAP
		# Give instructions for where to make bond between head and tail residues 
		sed -i "s/START/$pep_start/g" md_cyc_ini/tleap_cyc.in
		sed -i "s/END/$pep_end/g" md_cyc_ini/tleap_cyc.in
		# Edit the user-specified components
		sed -i "s/ANION/$anion/g" md_cyc_ini/tleap_cyc.in # default Na+
		sed -i "s/CATION/$cation/g" md_cyc_ini/tleap_cyc.in # default Cl-
		sed -i "s/WAT_BOX_TYPE/$wat_box_type/g" md_cyc_ini/tleap_cyc.in # default oct
		sed -i "s/WAT_BOX_SIZE/$wat_box_size/g" md_cyc_ini/tleap_cyc.in # default 10.0
		### MD INPUT FILES
		sed -i "s/END/$pep_end/g" md_cyc_ini/*.in # Replace "END" with the last residue of the peptide (i.e. the last residue of the entire ensemble) for the restraint masks 
		sed -i "s/RECLEN/$reclen/g" md_cyc_ini/mdeqrstr.in # Set the restraint mask on the receptor residues for the production run
		local nsteps=$((duration_ns*500000))
		sed -i "s/NSTEPS/$nsteps/g" md_cyc_ini/mdeqrstr.in # Set the number of steps for the production run
		
		### RUN tleap to generate rst and prmtop files
		tleap -f md_cyc_ini/tleap_cyc.in
		
		# Make directories for running simulations and make a list of all submission files for the simulations prepared in this script
		for ((i=1;i<=repeats;i++));
		do
			mkdir sim_"$duration_ns"ns_$i
			cp -r md_cyc_ini/sub_rigMDcyc.sh ./sim_"$duration_ns"ns_$i/ # Copy the prepared scripts to each simulation directory, so that all information for each simulation is together
			echo "$PWD"/sim_"$duration_ns"ns_$i/sub_rigMDcyc.sh >> ../submit_list_all.txt # Make a file with all the submit jobs made by this script
		done
		cd ../

	done
}

function prep_rigour(){
	local repeats=$1
	local duration_ns=$2
	local para_type=$3 # normal, scs, scrsub, mal, malimp
	local anion="${4:-Na+}"
	local cation="${5:-Cl-}"
	local wat_box_type="${6:-oct}"
	local wat_box_size="${7:-10.0}"

	module load ambertools/25.10

	
	if [ "$para_type" = "scrsub" ]; then
		ini_dir=md_rig_ini
		rm -rf $ini_dir
		cp -r ~/programs/My_Functions/Molecular_Dynamics/md_rig_ini_SCin+SUB $ini_dir
	elif [ "$para_type" = "mal" ]; then
		ini_dir=md_rig_ini
		rm -rf $ini_dir
		cp -r ~/programs/My_Functions/Molecular_Dynamics/md_rig_ini_MAL $ini_dir
	elif [ "$para_type" = "malimp" ]; then
		ini_dir=md_imp_ini
		rm -rf $ini_dir
		cp -r ~/programs/My_Functions/Molecular_Dynamics/md_imp_ini_MAL $ini_dir
	else
		ini_dir=md_rig_ini
		rm -rf $ini_dir
		cp -r ~/programs/My_Functions/Molecular_Dynamics/md_rig_ini $ini_dir
	fi	
	
	for path in pdbs_to_simulate/*.pdb
	do
		# Make directory and populate
		local file="${path##*/}" # get rid of the content before the /
		local protein="${file%.*}" # get rid of the content after the .
		echo $protein
		mkdir $protein
		cd $protein 
		: > submit_list_all.txt # Makes a new empty file with the name "submit_list_all.txt"
		cp ../pdbs_to_simulate/$protein.pdb system.pdb
		cp -r ../$ini_dir .
		pdb4amber -i system.pdb -o system_clean.pdb --nohyd
		rm system_clean_*
		
		# Get pep_end, the residue ID of the last peptide residue
		local pro_ter=$(grep TER -F system_clean.pdb)
		local pro_ter_array=($pro_ter)
		local pro_end=${pro_ter_array[-1]}
		
		### MODIFICATIONS TO SIMULATION FILES THAT ALL SIMULATIONS WILL USE TLEAP
		if [ "$para_type" = "normal" ]; then
			# Edit the user-specified components
			sed -i "s/ANION/$anion/g" md_rig_ini/tleap.in # default Na+
			sed -i "s/CATION/$cation/g" md_rig_ini/tleap.in # default Cl-
			sed -i "s/WAT_BOX_TYPE/$wat_box_type/g" md_rig_ini/tleap.in # default oct
			sed -i "s/WAT_BOX_SIZE/$wat_box_size/g" md_rig_ini/tleap.in # default 10.0
			### RUN tleap to generate rst and prmtop files
			tleap -f md_rig_ini/tleap.in
		elif [ "$para_type" = "scs" ]; then
			cp /external/workflows/Molecular_Dynamics/ncAAs/SCS*  md_rig_ini/.
			cp /external/workflows/Molecular_Dynamics/md_prep/tleap_scs_salts_template.in md_rig_ini/tleap_scs_salts.in
			sed -i "s/PDB_TLEAP_t3p/system_wb/g" md_rig_ini/tleap_scs_salts.in
			sed -i "s/PDB_TLEAP/system.pdb/g" md_rig_ini/tleap_scs_salts.in
			sed -i "s/PDB_OUT_t3p/system_wb/g" md_rig_ini/tleap_scs_salts.in
			tleap -f md_rig_ini/tleap_scs_salts.in
		elif [ "$para_type" = "scrsub" ]; then
			cp /external/workflows/Molecular_Dynamics/ncAAs/SCR*  md_rig_ini/.
			cp /external/workflows/Molecular_Dynamics/ligands/SUB*  md_rig_ini/.
			cp /external/workflows/Molecular_Dynamics/md_prep/tleap_scrsub_salts_template.in md_rig_ini/tleap_scrsub_salts.in
			sed -i "s/PDB_TLEAP_t3p/system_wb/g" md_rig_ini/tleap_scrsub_salts.in
			sed -i "s/PDB_TLEAP/system.pdb/g" md_rig_ini/tleap_scrsub_salts.in
			sed -i "s/PDB_OUT_t3p/system_wb/g" md_rig_ini/tleap_scrsub_salts.in
			tleap -f md_rig_ini/tleap_scrsub_salts.in
		elif [ "$para_type" = "mal" ]; then
			cp /external/workflows/Molecular_Dynamics/ligands/MAL*  md_rig_ini/.
			sed -i "s/PDB_TLEAP_t3p/system_wb/g" md_rig_ini/tleap_mal.in
			sed -i "s/PDB_TLEAP/system.pdb/g" md_rig_ini/tleap_mal.in
			sed -i "s/PDB_OUT_t3p/system_wb/g" md_rig_ini/tleap_mal.in
			tleap -f md_rig_ini/tleap_mal.in
		elif [ "$para_type" = "malimp" ]; then
			cp /external/workflows/Molecular_Dynamics/ligands/MAL*  md_imp_ini/.
			sed -i "s/PDB_TLEAP_t3p/system_wb/g" md_imp_ini/tleap_mal.in
			sed -i "s/PDB_TLEAP/system.pdb/g" md_imp_ini/tleap_mal.in
			sed -i "s/PDB_OUT_t3p/system_wb/g" md_imp_ini/tleap_mal.in
			tleap -f md_imp_ini/tleap_mal.in
		else
			echo "you have entered para_type: " $para_type
			echo "please give one of: normal, scs, scrsub, mal, or malimp"
			break
		fi

		### MD INPUT FILES
		sed -i "s/END/$pro_end/g" $ini_dir/*.in # Replace "END" with the last residue of the peptide (i.e. the last residue of the entire ensemble) for the restraint masks 
		local nsteps=$((duration_ns*500000))
		sed -i "s/NSTEPS/$nsteps/g" $ini_dir/mdeqrstr.in # Set the number of steps for the production run
		
		
		# Make directories for running simulations and make a list of all submission files for the simulations prepared in this script
		for ((i=1;i<=repeats;i++));
		do
			mkdir sim_"$duration_ns"ns_$i
			cp -r $ini_dir/sub_rigMD.sh ./sim_"$duration_ns"ns_$i/ # Copy the prepared scripts to each simulation directory, so that all information for each simulation is together
			echo "$PWD"/sim_"$duration_ns"ns_$i/sub_rigMD.sh >> submit_list_all.txt # Make a file with all the submit jobs made by this script
		done
		cd ../

	done
}


function md_continue(){
	local simdir=$1
	local repeats=$2
	local duration_ns=$3

	module load ambertools/25.10
	startdir=$PWD
	# Populate directory
	cd $simdir 
	: > "submit_list_rst_${repeats}x${duration_ns}ns.txt" # Makes a new empty file with the name "submit_list_all.txt"
	mkdir -p md_rst_ini
	cp -r /external/workflows/Molecular_Dynamics/md_rst_ini/* md_rst_ini/.
	
	# Get pep_end, the residue ID of the last peptide residue
	local pro_ter=$(grep TER -F ../system_clean.pdb)
	local pro_ter_array=($pro_ter)
	local pro_end=${pro_ter_array[-1]}

	### MD RST INPUT FILES
	
	local nsteps=$((duration_ns*500000))
	cp md_rst_ini/mdeqrstr_rst.in "mdeqrstr_rst_${duration_ns}ns.in" 
	sed -i "s/END/$pro_end/g" "mdeqrstr_rst_${duration_ns}ns.in" # Replace "END" with the last residue of the protein for the restraint masks 
	sed -i "s/NSTEPS/$nsteps/g" "mdeqrstr_rst_${duration_ns}ns.in" # Set the number of steps for the production run
	
	
	# Make files for running rst simulations and make a list of all submission files for the simulations prepared in this script
	for ((i=1;i<=repeats;i++));
	do
		cp "md_rst_ini/prodrun_rst.sh" "prodrun_rst_${duration_ns}ns_${i}.sh"
		sed -i "s/DURATION/$duration_ns/g" "prodrun_rst_${duration_ns}ns_${i}.sh"
		sed -i "s/REPEAT/$i/g" "prodrun_rst_${duration_ns}ns_${i}.sh"
		echo "${PWD}/prodrun_rst_${duration_ns}ns_${i}.sh" >> "submit_list_rst_${repeats}x${duration_ns}ns.txt" # Make a file with all the submit jobs made by this script
	done

	cd $startdir

}

function submit_from_list() {
    # 1. Use realpath to ensure absolute paths for Slurm nodes
    local sub_list=$(realpath "$1")
    local name="${2}_$(date +%Y%m%d%H%M%S)"
    local dependency_id="${3:-none}"
    local gpu_types="${4:-rtx2080ti|rtx4090|rtxa5000}"
    local split_job="${5:-0}"
    local job_days="${6:-2}"
    
    local dep_flag=()
    if [[ -n "$dependency_id" && "$dependency_id" != "none" ]]; then
        dep_flag=("--dependency=afterok:$dependency_id")
    fi
    
    if [ "$split_job" -eq 0 ]; then
        local job_file="submit_$name.job"
        cp ~/programs/My_Functions/Molecular_Dynamics/submit.job "$job_file"
        
        # Using ':' as sed delimiter to allow '/' and '|' in variables
        sed -i "s:NAME:$name:g" "$job_file"
        sed -i "s:SUB_LIST:$sub_list:g" "$job_file"
        sed -i "s:GPU_TYPES:$gpu_types:g" "$job_file"
        sed -i "s:JOB_DAYS:$job_days:g" "$job_file"
        
        sbatch --parsable "${dep_flag[@]}" "$job_file"
    else
        local total_lines=$(wc -l < "$sub_list")
        local lines_per_file=$(( (total_lines + split_job - 1) / split_job ))
        split -l $lines_per_file -d --additional-suffix=.txt "$sub_list" submit_list_
        
        local i=0
        for file in submit_list_0*; do
            local abs_file=$(realpath "$file")
            local job_file="submit_${name}_$i.job"
            cp ~/programs/My_Functions/Molecular_Dynamics/submit.job "$job_file"
            
            sed -i "s:NAME:${name}_$i:g" "$job_file"
            sed -i "s:SUB_LIST:$abs_file:g" "$job_file"
            sed -i "s:GPU_TYPES:$gpu_types:g" "$job_file"
            sed -i "s:JOB_DAYS:$job_days:g" "$job_file"
        
            sbatch --parsable "${dep_flag[@]}" "$job_file"
            i=$((i + 1))
        done
    fi
}

function submit_from_list_old() {
	
	local sub_list=$1
	local name="${2}_$(date +%Y%m%d%H%M%S)"
	local gpu_types="${3:-rtx2080ti|rtx4090|rtxa5000}" # Choose which GPUs should be used
	local split_job="${4:-1}"
	local job_days="${5:-2}" # Choose the days that the job should run for
	
	
	
	if [ "$split_job" -eq 1 ]; then
		cp ~/programs/My_Functions/Molecular_Dynamics/submit.job "submit_$name.job"
		sed -i "s/NAME/$name/g" submit_$name.job # Modify the job name to the working $name
		sed -i "s/SUB_LIST/$sub_list/g" submit_$name.job 
		sed -i "s/GPU_TYPES/$gpu_types/g" submit_$name.job 
		sed -i "s/JOB_DAYS/$job_days/g" submit_$name.job 
		sbatch submit_$name.job
	else
		local total_lines=$(wc -l < "$sub_list")
		local lines_per_file=$(( (total_lines + split_job - 1) / split_job )) # Round up to the nearest whole number
		split -l $lines_per_file -d --additional-suffix=.txt "$sub_list" submit_list_ # Split function
		local i=0
		for file in submit_list_0*;
		do
			cp ~/programs/My_Functions/Molecular_Dynamics/submit.job submit_$name_$i.job
			sed -i "s/NAME/"$name"_$i/g" submit_$name_$i.job # Modify the job name to the working $name
			sed -i "s/SUB_LIST/$file/g" submit_$name_$i.job
			sed -i "s/GPU_TYPES/$gpu_types/g" submit_$name_$i.job
			sed -i "s/JOB_DAYS/$job_days/g" submit_$name_$i.job
			sbatch submit_$name_$i.job
			local i=$((i + 1))
		done
	fi

}

