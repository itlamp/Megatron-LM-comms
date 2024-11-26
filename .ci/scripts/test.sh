#!/usr/bin/bash

__check_megatron_lm_linters_deps(){
     sudo python3 -m pip install -r ${MEGATRON_LM_ROOT}/.ci/requirements/requirements.txt
}

run_habana_megatron_lm_linters(){
    __check_megatron_lm_linters_deps

    export BASE_REF='master_next'
    if [ ! -z ${GIT_TARGET_BRANCH} ]; then
        pushd ${MEGATRON_LM_ROOT} && BASE_REF="$(git remote)/${GIT_TARGET_BRANCH}" && popd
    fi

    tox -e ALL -c ${MEGATRON_LM_ROOT}/.ci/scripts/tox_script/tox.ini
    __linters_status=$?
    if [ $__linters_status -ne 0 ]; then
        echo "FAILURE: Please check listed directories and fix all issues."
        echo "More about tests rules can be found in: https://confluence.habana-labs.com/display/Frameworks/Megatron-LM+CI"
        return $__linters_status
    fi
}
