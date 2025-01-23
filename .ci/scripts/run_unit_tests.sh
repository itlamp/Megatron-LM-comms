#!/bin/bash

__out_dir=""

usage()
{
    echo "  -h  | --help        Prints this help"
    echo "  -o  | --out_dir     Output folder to place test results"

    return 0
}

mlm_root_dir=${MEGATRON_LM_ROOT}

run_megatron_lm_unit_tests()
{
    while [ -n "$1" ]; do
        case "$1" in
            -o|--out_dir)
                shift
                out_dir=$1
            ;;
            -mlm|--mlm_root)
                shift
                mlm_root_dir=$1
            ;;
            -m|--mode)
                shift
                execution_mode=$1
            ;;
            -h|--help)
                usage
                exit 0
            ;;
            *)
                echo "The parameter $1 is not allowed"
                usage
                exit 1 #error
            ;;
        esac
        shift
    done

    if [[ $execution_mode == "lazy" ]]; then
        export PT_HPU_LAZY_MODE=1
        echo "*********** Running MLM unit tests in lazy mode ***********"
        unit_test_report_file="mlm_unit_test_report_lazy.csv.log"
    elif [ "$execution_mode" = "eager" ]; then
        export PT_HPU_LAZY_MODE=0
        export TORCH_DEVICE_BACKEND_AUTOLOAD=0
        echo "*********** Running MLM unit tests in eager mode ***********"
        unit_test_report_file="mlm_unit_test_report_eager.csv.log"
    fi

    echo "################ Environment variables ################"
    printenv
    echo "################ ################ ################"
    echo "Output directory $out_dir"
    result=0
    echo "Switching to Megatron LM Root $mlm_root_dir"
    cd $mlm_root_dir
    if [[ -z $out_dir ]]; then
        echo "Output directory is missing"
        usage
        return -1 #error
    else
        find './tests/unit_tests/' -name "__pycache__" | xargs rm -rf
        mkdir -p ${out_dir}/${execution_mode}
        xml_dir=${out_dir}/${execution_mode}
        mlm_sub_dirs=(./tests/unit_tests/*/)
        for mlm_sub_dir in "${mlm_sub_dirs[@]}"
        do
            mlm_sub_dir_name=$(echo "$mlm_sub_dir"| cut -d'/' -f 4)
            echo "Executing $mlm_sub_dir_name"
            file_report_name=${mlm_sub_dir//'/'/'_'}
            xml_report="${xml_dir}/${mlm_sub_dir_name}.xml"
            #set -o xtrace
            PT_HPU_GPU_MIGRATION=1 torchrun --nproc-per-node 8 --local_ranks_filter=0  -m pytest -vs tests/unit_tests/${mlm_sub_dir_name} --junitxml=${xml_report} \
            -rX -v -o junit_suite_name=${mlm_sub_dir_name} --ignore tests/unit_tests/transformer/moe
            return_code=$?
            if [ $return_code -ne 0 ]; then
                echo "Command failed for $mlm_sub_dir_name with return code $return_code"
                result=$return_code
            fi
        done

        mlm_moe_files=(./tests/unit_tests/transformer/moe/test_*.py)
        for mlm_file in "${mlm_moe_files[@]}"
        do
            mlm_test_file=$(echo "$mlm_file"| cut -d'/' -f 6)
            echo "Executing $mlm_test_file"

            basename="${mlm_test_file%.*}"
            xml_report="${xml_dir}/${mlm_test_file}.xml"
            PT_HPU_GPU_MIGRATION=1 torchrun --nproc-per-node 8 --local_ranks_filter=0  -m pytest -vs tests/unit_tests/transformer/moe/${mlm_test_file} --junitxml=${xml_report} \
            -rX -v -o junit_suite_name=${basename}
            return_code=$?
            if [ $return_code -ne 0 ]; then
                echo "Command failed for $mlm_test_file with return code $return_code"
                result=$return_code
            fi
        done
        python -um junitparser merge --glob ${xml_dir}/test_*.py.xml ${xml_dir}/transformer_moe.xml
        rm -rf ${xml_dir}/test_*.py.xml

        mlm_others=(./tests/unit_tests/test_*.py)
        for mlm_file in "${mlm_others[@]}"
        do
            mlm_test_file=$(echo "$mlm_file"| cut -d'/' -f 4)
            if [ "$mlm_test_file" = "test_utilities.py" ]; then
                echo "It is a utility file. Skipping $mlm_test_file"
                continue
            else
                echo "Executing $mlm_test_file"
            fi
            basename="${mlm_test_file%.*}"
            xml_report="${xml_dir}/${mlm_test_file}.xml"
            PT_HPU_GPU_MIGRATION=1 torchrun --nproc-per-node 8 --local_ranks_filter=0  -m pytest -vs tests/unit_tests/${mlm_test_file} --junitxml=${xml_report} \
            -rX -v -o junit_suite_name=${basename}
            return_code=$?
            if [ $return_code -ne 0 ]; then
                echo "Command failed for $mlm_test_file with return code $return_code"
                result=$return_code
            fi
        done
        python -um junitparser merge --glob ${xml_dir}/test_*.py.xml ${xml_dir}/others.xml
        rm -rf ${xml_dir}/test_*.py.xml
    fi

    # Test_Cmd="python $mlm_root_dir/.ci/scripts/report_generator.py $xml_dir/ $unit_test_report_file"

    # echo $Test_Cmd
    # (eval $Test_Cmd)
    # return_code=$?
    # if [ $return_code -ne 0 ]; then
    #     echo "Report generation completed with return code $return_code"
    #     result=$return_code
    # fi
    cd -
    echo "MLM Unit Tests Completed with result $result"
    return $result
}


