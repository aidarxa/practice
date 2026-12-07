/** @file @brief Deterministic host queue and real native-process readiness; not GPU coverage. */
#include "core/module_jobs.h"
#include "core/module_build.h"
#include "core/content_hash.h"
#include <atomic>
#include <chrono>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {
using namespace db;
using namespace std::chrono_literals;
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
template<class Action> void rejects(Action action) {
    bool failed=false;
    try {action();} catch (const std::exception&) {failed=true;}
    require(failed,"expected rejection");
}
void limits() {
    require(jitJobLimit(0)==1 && jitJobLimit(12)==12,"CPU detection fallback");
    require(defaultJitJobs()==std::min<size_t>(4,jitJobLimit()),"default slot count");
    for (size_t value:{size_t(1),size_t(4),size_t(12)})
        require(checkedJitJobs(value,12)==value,"valid manual slot count");
    rejects([] {checkedJitJobs(0,12);});
    rejects([] {checkedJitJobs(13,12);});
    rejects([] {runModuleJobs(1,0,[](size_t){});});
    rejects([] {runModuleJobs(1,jitJobLimit()+1,[](size_t){});});
    rejects([] {runModuleJobs(1,1,{});});
    rejects([] {runModuleJobs(std::numeric_limits<size_t>::max(),1,[](size_t){});});
    runModuleJobs(0,1,{});
}
void refill() {
    const auto slots=std::min<size_t>(4,jitJobLimit());
    std::vector<std::atomic<unsigned>> visits(19);
    for (auto& visit:visits) visit.store(0);
    std::atomic<unsigned> active{0},peak{0};
    std::promise<void> release,refilled;
    auto gate=release.get_future().share();
    auto refill_ready=refilled.get_future();
    auto run=std::async(std::launch::async,[&] {
        runModuleJobs(visits.size(),slots,[&](size_t index) {
            ++visits[index];
            const auto running=++active;
            auto old=peak.load();
            while (old<running && !peak.compare_exchange_weak(old,running)) {}
            if (index==0 && slots>1) gate.wait();
            if (index==slots) refilled.set_value();
            --active;
        });
    });
    const bool progresses=slots==1 || refill_ready.wait_for(5s)==std::future_status::ready;
    release.set_value();
    run.get();
    require(progresses,"free slot waited for unrelated first job");
    require(active==0 && peak<=slots,"pool exceeded slots or returned before completion");
    for (auto& visit:visits) require(visit==1,"job must run exactly once");
    std::vector<size_t> failed_visits;
    rejects([&] {runModuleJobs(19,1,[&](size_t index) {
        failed_visits.push_back(index);
        if (index==2) throw std::runtime_error("controlled build failure");
    });});
    require(failed_visits==std::vector<size_t>({0,1,2}),"failure must stop queued jobs");
}
void slotBound() {
    const auto slots=std::min<size_t>(4,jitJobLimit());
    std::promise<void> release,saturated,excess;
    auto gate=release.get_future().share();
    auto full=saturated.get_future(),extra=excess.get_future();
    std::atomic<size_t> entered{0};
    auto run=std::async(std::launch::async,[&] {
        runModuleJobs(19,slots,[&](size_t) {
            const auto running=++entered;
            if (running==slots) saturated.set_value();
            if (running==slots+1) excess.set_value();
            gate.wait();
        });
    });
    const bool full_pool=full.wait_for(5s)==std::future_status::ready;
    const bool too_many=extra.wait_for(20ms)==std::future_status::ready;
    release.set_value();
    run.get();
    require(full_pool && !too_many,"active build count must equal configured slots");
}
void write(const std::filesystem::path& path,const std::string& text) {
    std::ofstream out(path);
    out<<text;
    out.close();
    require(bool(out),"fixture file write");
}
/** @brief Two build slots: fast and third libraries become ready while slow compilation is gated. */
void nativeReadiness() {
    if (jitJobLimit()<2) return;
    ModuleArtifacts files({},false);
    const auto root=files.path();
    const auto gate=root/"release",compiler=root/"compiler.sh",pch=root/"headers.pch",manifest=root/"toolchain.manifest";
    require(mkfifo(gate.c_str(),0600)==0,"mkfifo");
    const int fd=open(gate.c_str(),O_RDWR|O_CLOEXEC);
    require(fd>=0,"open gate");
    write(compiler,"#!/bin/bash\nset -eu\nout=\nwhile (($#)); do if [[ $1 == -o ]]; then shift; out=$1; fi; shift; done\n"
                   "if [[ $out == */slow.o ]]; then read -r line < '"+gate.string()+"'; fi\nprintf fixture > \"$out\"\n");
    std::filesystem::permissions(compiler,std::filesystem::perms::owner_all);
    write(pch,"independent native-process fixture");
    std::string text="DB-PCUDA-PCH-1\ncompiler\t"+compiler.string()+"\npch\t"+pch.string()+"\nheader\t"+pch.string()+"\n";
    for (const auto* flag:{"-O0","-fPIC","-std=c++17","--acpp-targets=generic","--acpp-pcuda"})
        text+="compile_arg\t"+std::string(flag)+"\n";
    text+="file\t"+fileContentHash(compiler)+"\t"+compiler.string()+"\nfile\t"+fileContentHash(pch)+"\t"+pch.string()+"\n";
    write(manifest,text);
    CrystalConfig config;
    config.pcuda_manifest=manifest.string();
    config.jit_artifact_dir=root.string();
    config.jit_jobs=2;
    AdaptiveCppCompiler native(config);
    std::vector<KernelModuleSource> sources(3);
    sources[0].identity="slow";sources[1].identity="fast";sources[2].identity="third";
    ModuleCounters counters;ModuleBuildTiming timing;
    ModuleBuildSequence build(native,sources,2,counters,timing);
    auto second=std::async(std::launch::async,[&] {return build.module(1);});
    auto third=std::async(std::launch::async,[&] {return build.module(2);});
    const bool second_ready=second.wait_for(5s)==std::future_status::ready;
    const bool third_ready=third.wait_for(5s)==std::future_status::ready;
    const auto sent=::write(fd,"go\n",3);
    close(fd);
    build.finish();
    require(sent==3 && second_ready && third_ready,"native build/readiness retained a group barrier");
    require(std::filesystem::exists(second.get().path) && std::filesystem::exists(third.get().path),
            "readiness preceded the completed library");
    require(counters.compiler==3 && counters.linker==3 && timing.waves.size()==3,"private build observations");
    build.finish();
    require(counters.compiler==3,"join merged counters twice");
}
}
#ifdef DB_JIT_COMBINED_HOST_TEST
int moduleChecks(int,char**);
#endif
int main(int argc,char** argv) try {
#ifdef DB_JIT_COMBINED_HOST_TEST
    if (argc==3) return moduleChecks(argc,argv);
    moduleChecks(1,argv);
#endif
    limits();refill();slotBound();nativeReadiness();
    std::cout<<"JIT limits, queue refill and individual native readiness passed\n";
} catch (const std::exception& error) {
    std::cerr<<error.what()<<'\n';
    return 1;
}
