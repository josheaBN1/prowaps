#!/bin/bash

function prep_dis()
{
	#READ LAST RESIDUE NUMBER OF CPEP.PDB, GREP, VARIABLE END AND START don't forget to add receptor number
	module load amber/20.13/21.12
	# Get last residue number of receptor
	recter=$(grep TER -F receptor.pdb)
	recter_array=($recter)
	reclen=${recter_array[-1]}
	# Get pep_start, the residue ID of the first peptide residue
	pep_start=$((reclen+1))
	cp -r ~/programs/My_Functions/Molecular_Dynamics/md_cyc_ini .
		
	for file in peptides_dis/*
	do
		cpep=${file:13:-4}
		echo $cpep
		# Make directory and populate
		mkdir $cpep
		cd $cpep 
		cp ../peptides_dis/$cpep.pdb cpep.pdb
		sed -i '/OXT/d' cpep.pdb
		cat ../receptor.pdb cpep.pdb > system.pdb
		pdb4amber -i system.pdb -o system_clean.pdb --nohyd
		rm system_clean_*
		cp ../md_cyc_ini/tleap_cyc.in .
		# Get pep_end, the residue ID of the last peptide residue
		pepter=$(grep TER -F cpep.pdb)
		pepter_array=($pepter)
		peplen=${pepter_array[-1]}
		pep_end=$((reclen+peplen))
		# Make the bond between head and tail residues and get .prmtop and .rst
		sed -i '/START/d' tleap_cyc.in
		tleap -f tleap_cyc.in
		for i in 1 2 3
		do
			mkdir sim_300ns_$i
			cp -r ../md_cyc_ini/* ./sim_300ns_$i/
			sed -i "s/END/$pep_end/g" ./sim_300ns_$i/*.in
			#sed the submit.job to motify the name to the working $cpep
			sed -i "s/NAME/$cpep-sim$i/g" ./sim_300ns_$i/submit.job
		done
		cd ../

	done
}