#pragma once
#include <boost/interprocess/sync/interprocess_mutex.hpp>
#include <boost/interprocess/sync/scoped_lock.hpp>

namespace bip = boost::interprocess;

struct TestData{
    bip::interprocess_mutex mutex;
    uint64_t timestamp = 0;
};

class TestBuffer{
private:
    TestData* data_;

public:
    explicit TestBuffer(TestData* data):data_(data){}
    uint64_t read(){
        bip::scoped_lock<bip::interprocess_mutex> lock(data_->mutex);
        return data_->timestamp;
    }

    void write(uint64_t timestamp){
        bip::scoped_lock<bip::interprocess_mutex> lock(data_->mutex);
        data_->timestamp = timestamp;
    }
};

