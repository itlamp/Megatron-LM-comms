#!/bin/bash
workdir="../../tests/unit_tests/"
logdir="../../tests/unit_tests/logs"
[ -d ${logdir} ] && rm -rf ${logdir}
mkdir -p ${logdir}
temp="" sum="" regex='^[+-]?[0-9]+$'
dirList=() testList=() countList=()
passList=() failList=() errorList=() xfailList=() skipList=() collectlist=()
update_values(){
    temp=$(grep "== .*$1.* in .* ==" $2 | tail -1 |  sed "s/$1.*//"| awk '{print $NF}')
    if [ -z ${temp} ];then
        temp=0
    else
        [[ ${temp} =~ ${regex} ]] || temp=0
    fi
    return "${temp}"
}
count_tests (){
    name_of_test=$1
    torchrun --nproc-per-node 8 -m pytest -qq -s -v $1 --collect-only > $2.log 2>&1
    totalTests=$(grep ".* test.* collected in " $2.log | tail -1 | awk '{print $1}')
    var1=$((54-$3))
    var2=$((29-$5))
    #echo "---------------------------------------------------------------------------------------------------------------------------------"
    #printf "|%${var1}s$2\t|%${var2}s$4\t|${totalTests}\t|0\t|0\t|0\t|0\t|\n"
}
execute_tests (){
    name_of_test=$1
    name_of_log=$2
    timeout -k 9 150s bash -c "torchrun --nproc-per-node 8 -m pytest -s -v ${name_of_test} > ${name_of_log}.log 2>&1"
    #totalTests=$(grep " collected .* item" ${name_of_log}.log | tail -1 | awk '{print $3}')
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
mapfile -t modulesArray < <(find ./ -iname "test*.py" -print)
masterLoop=${#modulesArray[@]}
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
      wandb \
      git+https://github.com/fanshiqing/grouped_gemm@v1.1.2 > /dev/null
#echo "---------------------------------------------------------------------------------------------------------------------------------"
#printf "|%50sTest\t|%20sDirectory\t|Count\t|Pass\t|Fail\t|Error\t|Skip\t|\n"
STARTTIME=$(date +%s)
for (( jlooop=0; jlooop<${masterLoop}; ++jlooop ))
do
    fileName=${modulesArray[jlooop]##*/}
    testList+=("${fileName}")
    fileLength=${#fileName}
    rootName=$(echo ${modulesArray[jlooop]%${modulesArray[jlooop]#./*/}} | sed 's/\(.*\)\//\1/' |  sed 's/\(.*\)\.\//\1/')
    dirList+=("${rootName}")
    baseLength=${#rootName}
    execute_tests "${modulesArray[jlooop]}" "${fileName}" "${fileLength}" "${rootName}" "${baseLength}"
    #execute_tests "${modulesArray[jlooop]}" "exec_${rootName}_${fileName}"
done
ENDTIME=$(date +%s)
#echo "---------------------------------------------------------------------------------------------------------------------------------"
echo "-------------------------------------------------------------------------------------------------------------------------"
printf "|%50sTest\t|%20sDirectory\t|Count\t|Pass\t|Fail\t|Skip\t|\n"
for (( jlooop=0; jlooop<${masterLoop}; ++jlooop ))
do
    p_filename=${testList[jlooop]}
    p_dirname=${dirList[jlooop]}
    p_totaltests=${countList[jlooop]}
    p_totalpass=${passList[jlooop]}
    p_totalfail=${failList[jlooop]}
    p_totalskip=${skipList[jlooop]}
    p_fileLength=${#p_filename}
    p_baseLength=${#p_dirname}
    var1=$((54-${p_fileLength}))
    var2=$((29-${p_baseLength}))
    echo "-------------------------------------------------------------------------------------------------------------------------"
    printf "|%${var1}s${p_filename}\t|%${var2}s${p_dirname}\t|${p_totaltests}\t|${p_totalpass}\t|${p_totalfail}\t|${p_totalskip}\t|\n"
done
echo "-------------------------------------------------------------------------------------------------------------------------"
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
expectedPass=309
if [[ ${f_Pass} == ${expectedPass} ]];then
    echo "All ${expectedPass} expected tests passed."
    exit 0
else
    echo "Expected ${expectedPass} tests should pass, hence failed."
    exit 1
fi
