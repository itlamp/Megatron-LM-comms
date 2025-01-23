#!/bin/bash

# © 2024-2025 Intel Corporation

workdir="../../tests/unit_tests/"
logdir="../../tests/unit_tests/logs"
[ -d ${logdir} ] && rm -rf ${logdir}
mkdir -p ${logdir}
temp="" sum="" regex='^[+-]?[0-9]+$'
dirList=() testList=() countList=() incr=10
passList=() failList=() errorList=() xfailList=() skipList=()
update_values(){
    temp=$(grep "== .*$1.* in .* ==" $2 | tail -1 |  sed "s/$1.*//"| awk '{print $NF}')
    if [ -z ${temp} ];then
        temp=0
    else
        [[ ${temp} =~ ${regex} ]] || temp=0
    fi
    return "${temp}"
}
execute_tests (){
    name_of_test=$1
    name_of_log=$2
    incr=$((incr+1))
    echo "Executing ${name_of_test} ...."
    timeout -k 9 150s bash -c "torchrun --nproc-per-node 8 --master_port=256${incr} --local_ranks_filter=0 -m pytest -v ${name_of_test} > ${name_of_log}.log 2>&1"
    totalTests=$(grep -i -m1 "Running .* this shard" ${name_of_log}.log | awk '{print $2}')
    if [ -z ${totalTests} ];then
        totalTests=0
    else
        [[ ${totalTests} =~ ${regex} ]] || totalTests=0
    fi
    countList+=("${totalTests}")
    if [[ ${totalTests} == 0 ]];then
        failList+=("0")
        passList+=("0")
        skipList+=("0")
        xfailList+=("0")
    else
        update_values "passed" "${name_of_log}.log"
        temp_Passed=${temp}
        update_values "failed" "${name_of_log}.log"
        temp_Failed=${temp}
        update_values "error" "${name_of_log}.log"
        temp_Error=${temp}
        update_values "skipped" "${name_of_log}.log"
        temp_skipped=${temp}
        update_values "xfailed" "${name_of_log}.log"
        temp_xFailed=${temp}
        if [[ ${temp_Passed} == 0 ]] && [[ ${temp_Failed} == 0 ]] && [[ ${temp_Error} == 0 ]] && [[ ${temp_skipped} == 0 ]] && [[ ${temp_xFailed} == 0 ]];then
            failList+=("${totalTests}")
            passList+=("0")
            skipList+=("0")
            xfailList+=("0")
        else
            passList+=("${temp_Passed}")
            failList+=("$((temp_Error+temp_Failed))")
            skipList+=("${temp_skipped}")
            xfailList+=("${temp_xFailed}")
        fi
     fi
    mv ${name_of_log}.log ${logdir}/$4_${name_of_log}.log
}
cd ${workdir}
echo "Running tests from test/unit_tests/ directory..."
rm -rf ../conftest.py
mv conftest_gpu.py conftest.py
mapfile -t dirsArray < <(find ./ -not -path "./" -not -path "./__pycache__" -not -path "./logs" -maxdepth 1 -type d -exec basename {} \;)
dirsArray+=("self")
dirLoop=${#dirsArray[@]}
#test_utilities.py doesnt contain any tests, common function defined in it.
#test_scheduler.py,test_inference_utils.py,test_core_attention.py,test_aux_loss.py,test_attention_packed_seq.py
#Above files are failing in test collection and resulting in abnormal behaviour in results so skipping.
#Remove from below module once working.
mapfile -t modulesArray < <(find ./ -iname "test_*.py" \! -name 'test_utilities.py' \
                                \! -name 'test_core_attention.py' \
                                \! -name 'test_attention_packed_seq.py' -print)
masterLoop=${#modulesArray[@]}

old_dir=$(pwd)

# install tests requirements
##### For Mamba begin #####
pip3 uninstall -y triton && pip3 install triton==2.1.0
cd /tmp && \
    pip3 uninstall -y causal-conv1d && \
    git clone https://github.com/Dao-AILab/causal-conv1d.git && \
    cd causal-conv1d && \
    git checkout v1.2.2.post1 && \
    CAUSAL_CONV1D_FORCE_BUILD=TRUE pip3 install . && \
    cd .. && \
    rm -rf causal-conv1d
cd /tmp && \
    pip3 uninstall -y mamba-ssm && \
    git clone https://github.com/state-spaces/mamba.git && \
    cd mamba && \
    git checkout v2.0.3 && \
    MAMBA_FORCE_BUILD=TRUE pip3 install . && \
    cd .. && \
    rm -rf mamba
##### For Mamba end #####

pip3 install git+https://github.com/fanshiqing/grouped_gemm@v1.1.2

pip3 install --no-cache-dir \
      einops \
      flask-restful \
      nltk \
      pytest \
      pytest-cov \
      pytest_mock \
      pytest-random-order \
      sentencepiece \
      wrapt \
      zarr \
      tensorstore==0.1.45 \
      wandb  > /dev/null

cd "${old_dir}" || echo "failed to cd ${old_dir}"

STARTTIME=$(date +%s)
for (( jlooop=0; jlooop<${masterLoop}; ++jlooop ))
do
    fileName=${modulesArray[jlooop]##*/}
    testList+=("${fileName}")
    fileLength=${#fileName}
    rootName=$(echo ${modulesArray[jlooop]%${modulesArray[jlooop]#./*/}} | sed 's/\(.*\)\//\1/' |  sed 's/\(.*\)\.\//\1/')
    if [ -z ${rootName} ];then
        rootName="self"
    fi
    dirList+=("${rootName}")
    baseLength=${#rootName}
    execute_tests "${modulesArray[jlooop]}" "${fileName}" "${fileLength}" "${rootName}" "${baseLength}"
done
ENDTIME=$(date +%s)
touch ${logdir}/listOfFailures
for (( jlooop=0; jlooop<${masterLoop}; ++jlooop ))
do
    p_filename=${testList[jlooop]}
    p_dirname=${dirList[jlooop]}
    p_totalfail=${failList[jlooop]}
    if [[ ${p_totalfail} != 0 ]];then
        logs_file="${logdir}/${p_dirname}_${p_filename}.log"
        if [[ $(grep -c "short test summary info" ${logs_file}) != 0 ]];then
            tail +`grep -in "short test summary info" ${logs_file}  \
                | tail -1 | awk -F: '{print $1}'` ${logs_file}  \
                | sed -n '/short test summary info/,/====/p' \
                | tail -n +2  | head  -n -1 | awk '{print $NF}' >> ${logdir}/listOfFailures
        else
            grep -oP "FAILED\K .*::.*::.*" ${logs_file} | awk '{print $2}' > test.log
            sed -i '/FAILED$/d' test.log
            sed -i '/==$/d' test.log
            sed -i '/E$/d' test.log
            sed -i '/:$/d' test.log
            sed -i '/>$/d' test.log
            sed -i '/_$/d' test.log
            sed -i '/.py$/d' test.log
            awk '!seen[$0]++' test.log > test_new && mv test_new test.log
            cat test.log >> ${logdir}/listOfFailures
        fi
    fi
done
awk '/collecting ... collected/,EOF' ${logdir}/*.log
echo "----------------------------------END OF LOGS------------------------------------"
echo "------------------------Directory wise stats-------------------------------------"
echo "---------------------------------------------------------------------------------"
printf "|%24sDirectory\t|Total\t|Pass\t|Fail\t|Skip\t|xFail\t|\n"
for (( jlooop=0; jlooop<${dirLoop}; ++jlooop ))
do
    l_count=0 l_pass=0 l_fail=0 l_skip=0 l_xfail=0 
    for (( klooop=0; klooop<${masterLoop}; ++klooop ))
    do
        if [[ ${dirList[klooop]} == "${dirsArray[jlooop]}" ]];then
            l_count=$((${countList[klooop]}+l_count))
            l_pass=$((${passList[klooop]}+l_pass))
            l_fail=$((${failList[klooop]}+l_fail))
            l_skip=$((${skipList[klooop]}+l_skip))
            l_xfail=$((${xfailList[klooop]}+l_xfail))
        fi
    done
    var=$((33-${#dirsArray[jlooop]}))
    echo "---------------------------------------------------------------------------------"
    printf "|%${var}s${dirsArray[jlooop]}\t|${l_count}\t|${l_pass}\t|${l_fail}\t|${l_skip}\t|${l_xfail}\t|\n"
done
echo "---------------------------------------------------------------------------------"
f_Tests=$((${countList[@]/%/+}0))
f_Pass=$((${passList[@]/%/+}0))
f_Skip=$((${skipList[@]/%/+}0))
f_Fail=$((${failList[@]/%/+}0))
f_xFail=$((${xfailList[@]/%/+}0))
execTime=$((ENDTIME-STARTTIME))
execTime=$(echo ${execTime} | awk '{printf "%f", ($1/60)%60}')
echo "Total:${f_Tests}"
echo "Pass:${f_Pass}"
echo "Skip:${f_Skip}"
echo "Fail:${f_Fail}"
echo "xFail:${f_xFail}"
echo "Execution Time:${execTime} min"
expectedPass=396
if [[ $(cat ${logdir}/listOfFailures | wc -l) == 0 ]];then
    if [[ ${f_Pass} -ge ${expectedPass} ]];then
        echo "No Failures except xFails."
        echo "Job completed successfully."
        echo "Final Job Status 0"
        exit 0
    else
        echo "Minimum passing criteria doesn't meet.Only ${f_Pass} tests passed, expected ${expectedPass}."
        if [[ $(grep -i -c "failed to bind to" logs/*.log) != 0 ]];then
            echo "Failures due to : failed to bind to socket"
            grep -i -m1  "failed to bind to" ${logdir}/*.log | awk -F: '{print $1}'
        fi
        echo "Job failed."
        echo "Final Job Status 1"
        exit 1
    fi
else
    echo "$(cat ${logdir}/listOfFailures | wc -l) failure found:"
    cat ${logdir}/listOfFailures
    echo "Job failed."
    echo "Final Job Status 1"
    exit 1
fi