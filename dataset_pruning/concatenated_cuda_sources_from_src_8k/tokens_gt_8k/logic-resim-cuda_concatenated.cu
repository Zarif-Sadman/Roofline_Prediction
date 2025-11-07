================================================================================
PROGRAM: logic-resim-cuda
SOURCE FILES: 30
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/30: EvalMgr.h
// RELATIVE PATH: include/EvalMgr.h
////////////////////////////////////////////////////////////////////////////////

#ifndef EVALMGR_H
#define EVALMGR_H

#include "TruthTable.h"

#include <vector>
using std::vector;

class EvalMgr {
    private:
        vector<tTable*> evalList;

    public:
        EvalMgr(size_t s) { evalList.resize(s); }
        ~EvalMgr() { for(auto t:evalList) delete t; }

        void addTable(size_t& s, char* truth, size_t serial) {
            tTable* newTable = new tTable(s, truth);
            evalList[serial] = newTable;
        }

        tTable* getTable(size_t i) const { return evalList[i]; }

#ifdef TRUTH_DEBUG
        friend ostream& operator<<(ostream& os, EvalMgr mgr) {
            for (auto table: mgr.evalList)
                os << *table << endl;
        }
#endif
};

#endif


////////////////////////////////////////////////////////////////////////////////
// FILE 2/30: DelayMgr.cpp
// RELATIVE PATH: gate/DelayMgr.cpp
////////////////////////////////////////////////////////////////////////////////

#include "DelayMgr.h"


/* dUnitMemBlock */
/* ------------- */

// Get t * sizeof(dUnit) bytes of memory from block.
bool 
dBlock::getArray(size_t t, dUnit*& ret) {
    ret = _ptr;
    if(_ptr+t > _end) {
#ifdef DELAYMGR_DEBUG
    cout << "Allocate: " << ret << ", now ptr to: " << _end <<  endl;
#endif
        _ptr = _end; return false;
    }
    _ptr += t;
#ifdef DELAYMGR_DEBUG
    cout << "Allocate: " << ret << ", now ptr to: " << _ptr <<  endl;
#endif
    return true;
}

#ifdef DELAYMEM_DEBUG
// Print all content in block
ostream&
operator<<(ostream&os, dBlock& d) {
        dUnit* it = d._begin;
        size_t lineCounter = 1;
        while(it != d._ptr && (*it) < 1000)
        {
            cout << right << setw(4) << (*it);
            if (!(lineCounter%PRINTBLOCK)) cout << endl;
            ++it, ++lineCounter;
        }
}
#endif


/* dUnitRecycleList */
/* ---------------- */

// push the element 'p' to the beginning of the recycle list
void 
dRList::push_front(dUnit* p) {
    dUnit** tmp = (dUnit**)p;
    *tmp = _first;
    _first = p;
}

// pop out the first element in the recycle list
dUnit* 
dRList::pop_front() {
    if(!_first) return 0;
    dUnit* tmp = _first;
    _first = *(dUnit**)_first;
    return tmp;
}

// count the number of elements in the recycle list
size_t 
dRList::numElem() const {
    int num = 0;
    dUnit* tmp = _first;
    while(tmp) {
        num += 1;
        tmp = *(dUnit**)tmp;
    }
    return num;
}


/* DelayMgr */
/* -------- */

// Manage memory allocator of the dTable array
dUnit* 
DelayMgr::getMemArr(size_t t) {
    dUnit* ret = 0;
    size_t recycleSize = t;
    while (
        (recycleSize <= RSIZE) && 
        (_recycleList[recycleSize-1].empty())
    ) { ++recycleSize; }

    if (recycleSize <= RSIZE) {
        ret = _recycleList[recycleSize-1].pop_front();
        if (recycleSize -= t) {
#ifdef DELAYMGR_DEBUG
            cout << "Recycling Ret: " << ret << " to bin: " << recycleSize << endl;
#endif
            _recycleList[recycleSize-1].push_front(ret + t);
        }
    }
    else {
        size_t remain = _activeBlock->getRemainSize();
        if(!_activeBlock->getArray(t, ret)) {
            if(remain) {
#ifdef DELAYMGR_DEBUG
            cout << _activeBlock << " Recycling ret: " << ret << " to bin: " << remain << endl;
#endif
                _recycleList[remain-1].push_front(ret);
            }

            _activeBlock = new dBlock(_activeBlock, _blockSize);
            _activeBlock->getArray(t, ret);
        }
    }
    return ret;
}

// Get the currently allocated number of Block's
size_t 
DelayMgr::getNumBlocks() const {
    int num = 0;
    dBlock* tmp = _activeBlock;
    while(tmp) {
        tmp = tmp->getNextBlock();
        num += 1;
    }
    return num;
}

// Print out info of delay manager
#ifdef DELAYMEM_DEBUG
ostream& 
operator<<(ostream& os, DelayMgr& mgr) {
    cout << "=========================================" << endl
            << "=         Dtable Memory Manager         =" << endl
            << "=========================================" << endl
            << "* Dunit size            : " << sizeof(dUnit) << " Bytes" << endl
            << "* Block size            : " << sizeof(dUnit) * mgr._blockSize << " Bytes" << endl
            << "* Number of blocks      : " << mgr.getNumBlocks() << endl
            << "* Free mem in last block: " << mgr._activeBlock->getRemainSize()
            << endl
            << "* Recycle list          : " << endl;
    for (size_t i=0, line=1;i<RSIZE;i++) {
        size_t listSize = mgr._recycleList[i].numElem();
        if (listSize)
        {
            cout << "[" << i+1 << "] = " << setw(10) << left << listSize;
            ++line;
        }
        if(!line%PRINTBLOCK) cout << endl;
    }
    cout << endl
            << "* Block content         :  " << endl;
    dBlock* it = mgr._activeBlock;
    size_t blockNum = 0;
    while (it != nullptr)
    {
        cout << "Block " << blockNum << endl;
        cout << *it;
        cout << endl;
        it = it->getNextBlock(), ++blockNum;
    }
}
#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 3/30: DelayMgr.h
// RELATIVE PATH: gate/DelayMgr.h
////////////////////////////////////////////////////////////////////////////////

#ifndef DELAYMGR_H
#define DELAYMGR_H

#include <stdlib.h>
#include "util.h"

#define MAX_INPUT_PORT  6
#define MAX_DTUPLE 12
#define MAX_DTABLE MAX_DTUPLE * MAX_INPUT_PORT
#define RSIZE      MAX_DTABLE

typedef unsigned int dUnit;

typedef class dUnitMemBlock {
    friend class DelayMgr;
    dUnit*             _begin;
    dUnit*             _ptr;
    dUnit*             _end;
    dUnitMemBlock*     _nextBlock;

    dUnitMemBlock(dUnitMemBlock* n, size_t b) : _nextBlock(n) {
        _begin = _ptr = (dUnit*)malloc(b * sizeof(dUnit)); _end = _begin + b;
#ifdef DELAYMGR_DEBUG
        cout << "New block: " << this << " with begin:" << _begin << " end:" << _end << endl;
#endif
    }
    ~dUnitMemBlock() { free(_begin); }

    // Get the size of rxemaining memory in block
    inline size_t getRemainSize() const { return size_t(_end - _ptr); }
    // Clean the memory block
    inline void   reset() { _ptr = _begin; }
    // Get the next block
    inline dUnitMemBlock* getNextBlock() const { return _nextBlock; }


    bool getArray(size_t, dUnit*&);
#ifdef DELAYMGR_DEBUG
    friend ostream& operator<<(ostream&, dUnitMemBlock&);
#endif
} dBlock;

typedef class dUnitRecycleList {
    friend class DelayMgr;
    dUnit*      _first;

    dUnitRecycleList(): _first(0) {}
    ~dUnitRecycleList() {while (_first != nullptr) pop_front(); }

    void push_front(dUnit*);
    dUnit* pop_front();
    size_t numElem() const;
    // check whether the list is empty
    inline bool empty() const { return (_first)?false:true; }

} dRList;

class DelayMgr {
    private:
        size_t  _blockSize;
        dBlock* _activeBlock;
        dRList  _recycleList[RSIZE];

        dUnit* getMemArr(size_t);
        size_t getNumBlocks() const;
    public:
        DelayMgr(size_t b=MAX_DTABLE): _blockSize(b), _recycleList {} {
            _activeBlock = new dBlock(0, b);
        }
        ~DelayMgr() {
            dBlock* tmp = _activeBlock;
            while(tmp) {
                tmp = _activeBlock->getNextBlock();
                delete _activeBlock;
                _activeBlock = tmp;
            }
        }

        // Get memory address of dTable array
        inline dUnit* allocateArr(size_t arrSize) { return getMemArr(arrSize); }
        // Recycle deleted mem block
        inline void   freeArray(dUnit* p, size_t arrSize) { _recycleList[arrSize-1].push_front(p); }

#ifdef DELAYMGR_DEBUG
        friend ostream& operator<<(ostream&, DelayMgr&);
#endif
};

#endif


////////////////////////////////////////////////////////////////////////////////
// FILE 4/30: EvalMgr.h
// RELATIVE PATH: gate/EvalMgr.h
////////////////////////////////////////////////////////////////////////////////

#ifndef EVALMGR_H
#define EVALMGR_H

#include "TruthTable.h"

#include <vector>
using std::vector;

class EvalMgr {
    private:
        vector<tTable*> evalList;

    public:
        EvalMgr(size_t s) { evalList.resize(s); }
        ~EvalMgr() { for(auto t:evalList) delete t; }

        void addTable(size_t& s, char* truth, size_t serial) {
            tTable* newTable = new tTable(s, truth);
            evalList[serial] = newTable;
        }

        tTable* getTable(size_t i) const { return evalList[i]; }

#ifdef TRUTH_DEBUG
        friend ostream& operator<<(ostream& os, EvalMgr mgr) {
            for (auto table: mgr.evalList)
                os << *table << endl;
        }
#endif
};

#endif


////////////////////////////////////////////////////////////////////////////////
// FILE 5/30: Gate.cpp
// RELATIVE PATH: gate/Gate.cpp
////////////////////////////////////////////////////////////////////////////////

#include "Gate.h"

DelayMgr* const Gate::_dmemMgr = new DelayMgr;

Gate::Gate(tTable* table, size_t funcSer, size_t inputSize) :truthtable(table), truthIdx(funcSer) {
    if (inputSize)
        delaytable  = _dmemMgr->allocateArr(MAX_DTUPLE*inputSize);
    transtable.resize(inputSize+1);
}

Gate::~Gate() {
    _dmemMgr->freeArray(
        delaytable, MAX_DTUPLE*truthtable->input_size()
    );
}

void 
Gate::insert_delay(dUnit delay, short iPos, short dPos) {
    *(delaytable + (MAX_DTUPLE*iPos) + dPos) = delay;
}

inline const dUnit 
Gate::getDelay(char iPos, char dPos) const {
    return *(delaytable + (MAX_DTUPLE*iPos) + dPos);
}

#ifdef GATE_DEBUG
ostream& 
operator<<(ostream& os, Gate& gate) {
    cout << "Input Size: " << gate.truthtable->input_size() << endl;
    cout << "Truth table: "
        << (gate.truthtable) << endl
        << *(gate.truthtable) << endl
        << "Delay table: ";
    for(unsigned short i=0;i<gate.truthtable->input_size();++i)
        for(unsigned short j=0;j<MAX_DTUPLE;++j)
            cout << *(gate.delaytable + i*MAX_DTUPLE + j) << ' ';
    cout << endl;
    return os;
}
#endif


////////////////////////////////////////////////////////////////////////////////
// FILE 6/30: Gate.h
// RELATIVE PATH: gate/Gate.h
////////////////////////////////////////////////////////////////////////////////

#ifndef GATE_H
#define GATE_H

#include "Signal.h"
#include "DelayMgr.h"
#include "TruthTable.h"

typedef dUnit dTable;
class Gate
{
private:
    tTable*    truthtable;
    dTable*    delaytable;
    vector<tHistory*> transtable;

    static DelayMgr* const _dmemMgr;
    size_t truthIdx;
public:
    Gate(tTable*, size_t, size_t);
    ~Gate();

    void insert_delay(dUnit, short, short);
    inline const dUnit getDelay (char, char) const;

    inline void  insert_wire (tHistory* t, char p) { transtable[p] = t; }
    inline const tHistory* getSignal(char p) const { return transtable[p]; }
    inline vector<tHistory*>& getPortTable() { return transtable; }

    inline const size_t    getInputSize () const { return truthtable->input_size(); }
    inline const tTable*   getTruthTable() const { return truthtable; }
    inline const size_t&   getTruthIndex() const { return truthIdx; }
    inline const dTable*   getDelayTable() const { return delaytable; }

#ifdef GATE_DEBUG
    friend ostream& operator<<(ostream& os, Gate& gate);
#endif

#ifdef DELAYMGR_DEBUG
    void check_mem() { cout << _dmemMgr; }
#endif
};

#endif


////////////////////////////////////////////////////////////////////////////////
// FILE 7/30: GateMgr.h
// RELATIVE PATH: gate/GateMgr.h
////////////////////////////////////////////////////////////////////////////////

#ifndef GATEMGR_H
#define GATEMGR_H

#include "Gate.h"

#include <vector>
using std::vector;

typedef vector<Gate*>     GateList;

class GateMgr
{
private:
    GateList _gatelist;

public:
    GateMgr() {}
    ~GateMgr() { reset(); }


    void addGate (Gate* gate) { _gatelist.push_back(gate); }
    void reset   () { for(auto &g: _gatelist) delete g; _gatelist.clear(); }
    GateList& getList() { return _gatelist; }

};

#endif


////////////////////////////////////////////////////////////////////////////////
// FILE 8/30: TruthTable.cpp
// RELATIVE PATH: gate/TruthTable.cpp
////////////////////////////////////////////////////////////////////////////////

#include "TruthTable.h"

inline void
Value::insert(char pos, char value) {
    data |= (value<<(pos<<1));
}


#ifdef TRUTH_DEBUG
ostream&
operator<<(ostream& os, Value& val) {
    for(char i=0;i < 4;++i)
        os << (short)val.get(i);
    return os;
}
#endif


TruthTable::TruthTable(size_t& is, char* truth): isize(is) {
    short tableSize = TRUTHTABLE_SIZE(is);
    array = new VAL[VALARRSIZE(tableSize)];
    // Insert truth into array
    for(short pos=0;pos<tableSize;++pos)
        (array + (pos>>2))->insert(pos&3, *(truth+pos) - '0');
}

inline void 
TruthTable::insert(short& pos, char& val) {
    (array + (pos>>2))->insert(pos&3, val);
}

#ifdef TRUTH_DEBUG
ostream&
operator<<(ostream& os, TruthTable& table) {
    size_t tableSize = TRUTHTABLE_SIZE(table.isize);
    tableSize = VALARRSIZE(tableSize);
    os << &table << " Truth: " << (size_t)table.isize << ' ';
    for(unsigned char i=0;i < tableSize;++i)
        os << (*(table.array+i));
    return os;
}
#endif


////////////////////////////////////////////////////////////////////////////////
// FILE 9/30: TruthTable.h
// RELATIVE PATH: gate/TruthTable.h
////////////////////////////////////////////////////////////////////////////////

#ifndef TRUTHTABLE_H
#define TRUTHTABLE_H
#include "util.h"

#include <stdlib.h>
#include <cmath>

#define TRUTHTABLE_SIZE(i)    short(pow(4, i))
#define VALARRSIZE(t)         (t&3)?(t>>2)+1:(t>>2)

typedef class Value {
    private:
        char data;

    public:
        Value(): data(0) {}
        ~Value() {}

        // insert value
        inline void insert(char, char);
        // get value
        inline char get(char pos) { return (data >> (pos<<1)) & 3; }

#ifdef TRUTH_DEBUG
        friend ostream& operator<<(ostream&, Value&);
#endif
} VAL;

typedef class TruthTable {
    private:
        VAL* array; // Store truth table address
        char isize; // Store input size of truth table

    public:
        TruthTable(size_t&, char*);
        ~TruthTable() { delete [] array; }

        inline void insert(short&, char&);
        inline const char get   (short& pos) const { return (array+(pos>>2))->get(pos&3); }
        inline const size_t input_size() const { return isize; }

        inline const VAL* getVAL() const { return array; }

#ifdef TRUTH_DEBUG
        friend ostream& operator<<(ostream&, TruthTable&);
#endif
} tTable;

#endif


////////////////////////////////////////////////////////////////////////////////
// FILE 10/30: main.cpp
// RELATIVE PATH: main/main.cpp
////////////////////////////////////////////////////////////////////////////////

#include "vcdParser.h"
#include "interParser.h"
#include "FileReader.h"
#include "Simulator.h"
#include "VCD.h"
#include "SAIF.h"



using namespace std;

tUnit getDumpRange(char* c) {
   tUnit t = 0;
   while(*c != 0) {
      t = t*10 + (tUnit)(*c-'0'); ++c;
   }
   return t;
}

int
main(int argc, char** argv)
{
   tUnit dumpOn = getDumpRange(argv[3]), dumpOff = getDumpRange(argv[4]);
   string outFileName(argv[5]);

   FileReader vcdFile(argv[2]);
   FileReader interFile(argv[1], vcdFile.getFileEnd());

   Simulator simulator(dumpOff);
   interParser iParser(&simulator);
   char* interStopPtr = iParser.parseHeader(interFile.getPtr());

   vcdParser vParser(iParser.getWireMgr(), dumpOff);
   vParser.parseAll(vcdFile.getPtr());
   #ifdef TIME
      cout << "Done vcd Parser!" << endl;
   #endif

   SAIFprinter sprinter(dumpOn, dumpOff, outFileName, vParser.getSAFIHeader(), iParser.getTransC(),vParser.getModCounter());
   iParser.parseInst(interStopPtr, &sprinter);

   return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 11/30: FileReader.h
// RELATIVE PATH: parser/FileReader.h
////////////////////////////////////////////////////////////////////////////////

#ifndef FILEREADER_H
#define FILEREADER_H

#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <string>

using std::string;

class FileReader {
    private:
        char* filename;
        char* ptr;
        struct stat sb;

    public:
        FileReader(char* f, void* pPos = NULL): filename(f) {
            int fd = open(filename, O_RDONLY);
            fstat(fd, &sb);
            ptr = static_cast<char*>(mmap(
                pPos, sb.st_size, PROT_READ, MAP_SHARED, fd, 0));
        }
        ~FileReader() { close(); }

        void close() {
            if (ptr != MAP_FAILED)
                munmap(ptr, sb.st_size);
        }

        inline char* getPtr     () const { return ptr; }
        inline void* getFileEnd () const { return (void*)(ptr+sb.st_size); }
        inline off_t getFileSize() const { return sb.st_size; }
};

#endif


////////////////////////////////////////////////////////////////////////////////
// FILE 12/30: SAIF.cpp
// RELATIVE PATH: parser/SAIF.cpp
////////////////////////////////////////////////////////////////////////////////

#include "SAIF.h"

using std::to_string;

SAIFprinter::SAIFprinter
(tUnit on, tUnit off, string& f, string& mName, size_t TransC, short modc)
: filename(f), dumpOff(off), dumpOn(on), modC(modc),
        buffer_size(TransC), counter(0)
        //, saiffile(filename, std::ios::out) { 
{
    buffer.reserve(TransC+1);


    string Header = "(SAIFILE\n(SAIFVERSION \"2.0\")\n(DIRECTION \"backward\")\n(DESIGN )\nDIVIDER / )\n(TIMESCALE 1 ps)\n(DURATION " + to_string(off-on) + ")\n" + mName + "(NET\n";
    buffer.push_back(Header);
    // saiffile << Header;
}

void 
SAIFprinter::dump(sWire* w) {
    tHistory*   His  = w->getHis();
    if (His->isDeleted()) return ;
    string      name = w->getName();
    char        prevV, currV;
    tUnit       prevT, currT,
                T0 = 0, T1 = 0, TX = 0;
    size_t      i=0,
                size = His->size();

    for(;i < size && (*His)[i].t < dumpOn;++i) {}

    prevT = dumpOn         , prevV = His->getValue(i-1);
    currT = His->getTime(i), currV = His->getValue(i)  ;

    while(i < size && currT < dumpOff) {
        switch (prevV) {
            case 0: T0 += (currT-prevT); break;
            case 1: T1 += (currT-prevT); break;
            case 2:
            case 3: TX += (currT-prevT); break;
        }

        prevT = currT, prevV = currV;
        ++i;
        currT = His->getTime(i), currV = His->getValue(i);
    }

    switch (prevV) {
        case 0: T0 += (dumpOff-prevT); break;
        case 1: T1 += (dumpOff-prevT); break;
        case 2:
        case 3: TX += (dumpOff-prevT); break;
    }

    string result = '(' + name + "\n(T0 " + to_string(T0) + ") (T1 " \
            + to_string(T1) + ") (TX " + to_string(TX) + ")\n(TC  0) (IG 0 )\n)\n";
    buffer.push_back(result);
    // saiffile << result;
}

void 
SAIFprinter::close() {
    fstream saiffile(filename, std::ios::out);

    for (size_t i=0;i<buffer.size();++i) {
        saiffile << buffer[i];
    }

    for(short i=0;i<modC+2;++i)
        saiffile << ")\n";
    saiffile.close();
}



////////////////////////////////////////////////////////////////////////////////
// FILE 13/30: SAIF.h
// RELATIVE PATH: parser/SAIF.h
////////////////////////////////////////////////////////////////////////////////

#ifndef SAIF_H
#define SAIF_H

#include "Wire.h"

#include <string>
#include <fstream>
using std::string;
using std::fstream;


class SAIFprinter{
    private:
        vector<string>  buffer;
        size_t          buffer_size,
                        counter;
        short           modC;
        string          filename;
        // fstream         saiffile;

        tUnit dumpOn, dumpOff;
    public:
        SAIFprinter(tUnit, tUnit, string&, string&, size_t, short);
        ~SAIFprinter() {
            
        }

        void dump(sWire*);
        void close();
};

#endif


////////////////////////////////////////////////////////////////////////////////
// FILE 14/30: VCD.cpp
// RELATIVE PATH: parser/VCD.cpp
////////////////////////////////////////////////////////////////////////////////

#include "VCD.h"
#include "util.h"

#include <climits>
#include <fstream>
using std::fstream;
using std::to_string;

string const VCDprinter::varDecl = "$var wire ";
string const VCDprinter::endDecl = " $end\n";


// Helper functions
vNode& 
VCDprinter::get(const tUnit& t) {
    TimeList::iterator node = timelist.find(t);
    if (node != timelist.end()) {
        return *(node->second);
    } else {
        vNode* n = new vNode();
        timelist.insert(std::pair<tUnit, vNode*>(t,n));
        return *n;
    }
}

string 
VCDprinter::assignSymbol(size_t s) {
    string symbol;
    if (s == 0) return "0";
    while (s != 0) {
        symbol = symbolPrefab[s%symbolLength] + symbol;
        s = s / symbolLength;
    }
    return symbol;
}

tUnit 
VCDprinter::getCurrTrans
(vector<size_t>& head, mWire& wire, string& value, size_t size) {
    tUnit currT = -1;
    vector<tUnit> headTime(size, 0);

    // Get next trans time
    for (size_t i = 0;i<size;++i) {
        headTime[i] = wire[i]->getTime(head[i]+1);
        if (headTime[i] < currT) currT = headTime[i];
    }

    // Update head and value if next trans time equals to next trans time
    for (size_t i=0;i<size;++i) {
        if (headTime[i] == currT) {
            ++head[i]; value[i] = vDecoder(wire[i]->getValue(head[i]));
        }
    }
    return currT;
}

string 
VCDprinter::strip(string& v, size_t s) {
    // if (v[0] == '1') return v;
// 
    // char extend = v[0];
    // size_t i = 1;
    // while(i < s && v[i] == extend) ++i;
// 
    // if (v[i] == '1' && extend == '0')
        // i += 1;
// 
    // return v.substr(i-1);
    return v;
}

// Public func
void 
VCDprinter::dump(sWire& wire, string& symbol) {
    size_t head = 0;
    tHistory* his = wire.getHis();
    tUnit currT = his->getTime(0);

    if (dumpOn != 0) {
        // Add init value
        get(0).addTrans("x"+symbol);

        // Update head to closet trans after(or equal) dumpOn
        while (currT < dumpOn && currT != (tUnit)-1) {
            ++head; currT = his->getTime(head);
        }

        // If closet trans not equal to dumpOn, add closet trans before dumpOn
        if (currT != dumpOn) {
            if (his->getValue(head-1) != valueX)
                get(dumpOn).addTrans(vDecoder(his->getValue(head-1))+symbol);
        }
    }

    while (currT != (tUnit)-1 && currT < dumpOff) {
        get(currT).addTrans(vDecoder(his->getValue(head))+ symbol);
        ++head; currT = his->getTime(head);
    }

    // if (his->getValue(head-1) != valueX)
    //     get(dumpOff).addTrans("x"+symbol);
}

void 
VCDprinter::dump(mWire& wire, string& symbol) {
    size_t size = wire.getSize();

    vector<size_t>    head(size, 0);
    tUnit  currT = -1;
    string value;
    value.resize(size);

    if (dumpOn != 0) {
        // Add init value
        get(0).addTrans("bx "+symbol);


        // Update head to closet trans before dumpOn
        for (size_t i=0;i<size;++i) {
            while (wire[i]->getTime(head[i]+1) < dumpOn) ++head[i];
            if (currT > wire[i]->getTime(head[i]+1)) currT = wire[i]->getTime(head[i]);
        }

        // If closet trans not equal to dumpOn, add closet trans before dumpOn
        if (currT != dumpOn) {
            for (size_t i=0;i<size;++i) {
                value[i] = vDecoder(wire[i]->getValue(head[i]));
            }
            if (strip(value, size) != "x")
                get(dumpOn).addTrans('b'+strip(value,size)+' '+symbol);
        }
    }
    else {
        // Add trans at time 0
        for (size_t i=0;i<size;++i) {
            value[i] = vDecoder(wire[i]->getValue(0));
        }
        get(dumpOn).addTrans('b'+strip(value,size)+' '+symbol);
    }

    currT = getCurrTrans(head, wire, value, size);
    while (currT != (tUnit)-1 && currT < dumpOff) {
        get(currT).addTrans('b'+strip(value,size)+' '+symbol);
        currT = getCurrTrans(head, wire, value, size);
    }

    // get(dumpOff).addTrans("bx "+symbol);
}

void 
VCDprinter::dump(Wire* wire, size_t serial) {
    size_t size = wire->getSize();
    string symbol = assignSymbol(serial);
    wireDecl += varDecl + to_string(wire->getSize()) + ' ' + \
                symbol + ' ' + wire->getDecl() + endDecl;

    if (size > 1)
        dump(*(mWire*)wire, symbol);
    else
        dump(*(sWire*)wire, symbol);
}

void 
VCDprinter::print(string& moduleDecl, string& endHeader) {
    TimeList::const_iterator node = timelist.begin();
    fstream vcdfile(filename, std::ios::out);

    vcdfile << "$timescale 1ps $end\n";
    vcdfile << moduleDecl;
    vcdfile << wireDecl;
    vcdfile << endHeader;
    vcdfile << node->second->transition;
    vcdfile << "$end\n";
    ++node;
    for (;node != timelist.end(); ++node)
    {
        vcdfile << '#' << node->first << '\n';
        vcdfile << node->second->transition;
    }
    vcdfile.close();
}



////////////////////////////////////////////////////////////////////////////////
// FILE 15/30: VCD.h
// RELATIVE PATH: parser/VCD.h
////////////////////////////////////////////////////////////////////////////////

#ifndef VCD_H
#define VCD_H

#include "Wire.h"

#include <map>
using std::map;

const char symbolPrefab[] = {
    '0','1','2','3','4','5','6','7','8','9',
    'a','b','c','d','e','f','g','h','i','j',
    'k','l','m','n','o','p','q','r','s','t',
    'u','v','w','x','y','z',
    '[',']','\"','\'','?','!','@','#','$','%',
    '^','&','*','{','}','(',')','<','>',':',
    ';','|','\\','+','=','/','~','`','_','-',
    '.',',',
    'A','B','C','D','E','F','G','H','I','J',
    'K','L','M','N','O','P','Q','R','S','T',
    'U','V','W','X','Y','Z'
};

const short symbolLength = 94;

typedef class VCDNode {
    friend class VCDprinter;
    string transition;


    VCDNode () { transition.reserve(1000); };
    ~VCDNode() {}
    void addTrans(string trans) { transition += trans + '\n'; }
} vNode;

typedef map<tUnit, VCDNode*> TimeList;

class VCDprinter {
        const static string varDecl;
        const static string endDecl;

    private:
        TimeList timelist;
        tUnit dumpOn;
        tUnit dumpOff;
        string wireDecl;
        string filename;

        vNode& get(const tUnit&);
        string assignSymbol(size_t);
        tUnit getCurrTrans(vector<size_t>&, mWire&, string&, size_t);
        string strip(string&, size_t);

    public:
        VCDprinter(tUnit on, tUnit off, string& f) :dumpOn(on), dumpOff(off), filename(f) {}
        ~VCDprinter() {}


        void dump(sWire&, string&);
        void dump(mWire&, string&);
        void dump(Wire*, size_t);
        void print(string&, string&);
};

#endif


////////////////////////////////////////////////////////////////////////////////
// FILE 16/30: getChar.h
// RELATIVE PATH: parser/getChar.h
////////////////////////////////////////////////////////////////////////////////

#ifndef GETCHAR_H
#define GETCHAR_H

#include <string>
#define ULL unsigned long long

using std::string;
using std::vector;

static char*  jump(char*&, size_t=1);
static char*  jumpline(char*&, size_t=1);
static string getString(char*&, size_t=1);
static size_t getSizeT(char*&, size_t=0);
static ULL    getULL(char*&, ULL=0);
static bool   myCmp(char*, const char*, size_t);


static char*
jump(char*& c, size_t s) {
    char* jumper = c;
    while(s != 0) {
        if ((*jumper == ' ') || (*jumper == '\n'))
            --s;
        ++jumper;
    }
    return jumper;
}

static char*
jumpline(char*& c, size_t s) {
    char* jumper = c;
    while(s) { if(*jumper == '\n') --s; ++jumper; }
    return jumper;
}

static string
getString(char*& c, size_t s) {
    string raw;
    while(s) {
        if(*c == ' ' || *c == '\n') --s;
        raw.push_back(*c); ++c;
    }
    raw.pop_back();
    return raw;
}

static size_t
getSizeT(char*& c, size_t value) {
    while( *c != ' ' && *c != '\n') { value = value*10 + (size_t)(*c-'0'); ++c; }
    ++c;
    return value;
}

static ULL
getULL(char*& c, ULL value) {
    while( *c != ' ' && *c != '\n') { value = value*10 + (size_t)(*c-'0'); ++c; }
    ++c;
    return value;
}

static bool
myCmp(char* c, const char* p, size_t s) {
    size_t i = 0;
    while(s) {
        if (*(c+i) != *(p+i)) {
            return false;
        }
        --s, ++i;
    }
    return true;
}

#endif


////////////////////////////////////////////////////////////////////////////////
// FILE 17/30: interParser.cpp
// RELATIVE PATH: parser/interParser.cpp
////////////////////////////////////////////////////////////////////////////////

#include "interParser.h"
#include "getChar.h"

#include<algorithm>
using std::sort;

char*
interParser::parseHeader(char* c) {
    char* begin = c;
    parseInit(c, lineCounter);

    lineCounter = 0;
    while(lineCounter < EvalC)
        parseEval(c, lineCounter);
    _simulator->addEvalMgr(h_eTable, EvalC);

    lineCounter = 0;
    while(lineCounter < AssignedC)
        parseAssign(c, lineCounter);

    lineCounter = 0;
    while (iWireC > 0) {
        parseIWire(c, lineCounter);
        --iWireC;
    }

    while (oWireC > 0) {
        parseOWire(c, lineCounter);
        --oWireC;
    }
    return c;
}

char* 
interParser::parseInst(char* c, SAIFprinter* saif) {
    lineCounter = 0;
    _printer = saif;
    while(lineCounter < BlockC) {
        parseBlock(c, lineCounter);
    }

    for (auto& w: _wMgr->getsWireList()) {
        _printer->dump(w);
    }
    _printer->close();
    return c;
}

void
interParser::parseInit(char*& c, size_t& serial) {
    TransC    = getSizeT(c, 0);
    iWireC    = getSizeT(c, 0);
    oWireC    = getSizeT(c, 0);
    AssignedC = getSizeT(c, 0);
    EvalC     = getSizeT(c, 0);
    BlockC    = getSizeT(c, 0);
    StartCPU  = getSizeT(c, 0);

    _wMgr = new WireMgr(TransC, iWireC+oWireC);
    _gMgr = new GateMgr();
    _eMgr = new EvalMgr(EvalC,  0);

    size_t tableSize = EvalC*TRUTH_SIZE;
    h_eTable = new char[tableSize];
    truth_iPortSize.reserve(EvalC);

    ++serial;
}

void
interParser::parseEval(char*& c, size_t& serial) {
    size_t is = getSizeT(c, 0);
    (*_eMgr)[serial] = new tTable(is, c);

    truth_iPortSize.push_back((char)is);

    size_t  head = serial*TRUTH_SIZE,
            counter = 0;

    // Parse truth into cache
    while (*c != '\n') {
        h_eTable[head + (counter>>2)] |= (((*c)-'0')<<(counter&3)*2);
        ++c, ++counter;
    }
    ++c;

    h_eTable[head+TRUTH_SIZE-1] = (char)is;

    ++serial;
}

void
interParser::parseIWire(char*& c, size_t& serial) {
    size_t size = getSizeT(c, 0);
    string name = getString(c, 1);
    size_t msb, lsb;
    if (size > 1) {
        msb = getSizeT(c);
        lsb = getSizeT(c);
        _wMgr->addmWire(name, size, serial, msb, lsb, true);
    }
    else          _wMgr->addsWire(name, size, serial, true);

    serial += size;
}

void
interParser::parseOWire(char*& c, size_t& serial) {
    size_t size = getSizeT(c, 0);
    string name = getString(c, 1);
    size_t msb, lsb;
    if (size > 1) {
        msb = getSizeT(c);
        lsb = getSizeT(c);
        _wMgr->addmWire(name, size, serial, msb, lsb, false);
    }
    else          _wMgr->addsWire(name, size, serial, false);

    serial += size;
}

void
interParser::parseAssign(char*& c, size_t& serial) {
    size_t l = getSizeT(c, 0);
    size_t r = getSizeT(c, 0);

    _wMgr->connectWire(l, r);
    ++serial;
}

void
interParser::parseBlock(char*& c, size_t& serial) {
    #ifdef DEBUG_LIB
    cout << "Block " << serial << endl;
    #endif
    if (serial == StartCPU)
        _simulator->cleanGPU();
    if (serial < StartCPU) {
        // Pop from Device
        popC = getSizeT(c, 0);
        while (popC) {
            wireSer = getSizeT(c, 0);
            _simulator->popTrans(wireSer);
            --popC;
        }

        // Delete from Host
        delC = getSizeT(c, 0);
        while (delC) {
            swire = _wMgr->getsWire(getSizeT(c, 0));
            _printer->dump(swire);
            toBeDel.push_back(swire);
            --delC;
        }
        for (size_t i=0;i < toBeDel.size();++i) {
            toBeDel[i]->remove();
        }
        toBeDel.clear();

        // Add to Device
        addC = getSizeT(c, 0);
        while (addC) {
            wireSer = getSizeT(c, 0);
            _simulator->addTrans((*_wMgr)[wireSer], wireSer);
            --addC;
        }

        // Parse Gate
        Gcounter = 0;
        simulateSize = 0;
        while(Gcounter < C_PARALLEL_LIMIT) {
            parseGate(c, Gcounter);
        }
        _simulator->addGateMgr(h_gate, simulateSize);
        _simulator->simulateBlock(h_oWireArr, oWireSer, expArray);
    }
    else {
        _gMgr->reset();
        c = jumpline(c); // Pop from Device
        size_t delCounter = getSizeT(c, 0);
        for (size_t i=0;i<delCounter;++i) {
            swire = _wMgr->getsWire(getSizeT(c, 0));
            _printer->dump(swire);
            toBeDel.push_back(swire);
        }
        for (size_t i=0;i < toBeDel.size();++i) {
            toBeDel[i]->remove();
        }
        toBeDel.clear();

        c = jumpline(c); // Add to Device
        Gcounter = 0;
        while(Gcounter < gateC) {
            parseGate(c, Gcounter, false);
        }
        _simulator->simulateBlock(_gMgr->getList());
    }
    ++serial;
}

void 
interParser::parseGate(char*& c, size_t& serial, bool useGPU) {
    size_t funcSer = getSizeT(c, 0);
    if (useGPU) {
        size_t iPortSize    = truth_iPortSize[funcSer];
        size_t inputSizeArr[MAX_INPUT_PORT] = {0};

        h_gate[serial].funcSer = funcSer;
        if (funcSer >= EvalC) { oWireSer[serial] = 0; ++serial; return ; }

        for(unsigned short i=0;i < iPortSize; ++i) {
            wireSer = getSizeT(c, 0);
            h_gate[serial].iPort[i] = _simulator->getTrans(wireSer);
            inputSizeArr[i] = (*_wMgr)[wireSer]->size();
        }

        sort(inputSizeArr, inputSizeArr + 6);
        expArray[serial][0] = inputSizeArr[5] + inputSizeArr[3] + inputSizeArr[2] + inputSizeArr[4] + inputSizeArr[1] + inputSizeArr[0] + 2;
        expArray[serial][1] = inputSizeArr[0];
        expArray[serial][2] = inputSizeArr[0] + 1;

        oWireSer[serial] = getSizeT(c, 0);
        h_oWireArr[serial] = (*_wMgr)[oWireSer[serial]];

        for(unsigned short i=0;i < iPortSize * MAX_DTUPLE; ++i) 
            h_gate[serial].dTable[i] = getSizeT(c, 0);
        ++simulateSize;
    } else {
        if (funcSer >= EvalC)  { ++serial; return; }

        tTable* table     = (*_eMgr)[funcSer];
        size_t  inputSize = table->input_size();
        Gate* gate = new Gate(table, funcSer, inputSize);

        for(unsigned short i=0;i < inputSize+1; ++i)
            gate->insert_wire((*_wMgr)[getSizeT(c, 0)], i);

        for(unsigned short i=0;i < inputSize; ++i) {
            for(unsigned short d=0; d < MAX_DTUPLE; ++d) {
                gate->insert_delay(getSizeT(c), i, d);
            }
        }

        _gMgr->addGate(gate);
    }
    ++serial;
}

char*
interParser::jumpBlock(char* c) {
    size_t gateC = getSizeT(c, 0);
    return jumpline(c, gateC);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 18/30: interParser.h
// RELATIVE PATH: parser/interParser.h
////////////////////////////////////////////////////////////////////////////////

#ifndef INTERPARSER_H
#define INTERPARSER_H

#include "WireMgr.h"
#include "TruthTable.h"
#include "GateMgr.h"
#include "Simulator.h"
#include "SAIF.h"

#include <vector>
using std::vector;

typedef vector<tTable*> EvalMgr;

class interParser {
    private:
        WireMgr* _wMgr;
        GateMgr* _gMgr;
        EvalMgr* _eMgr;

        SAIFprinter* _printer;
        Simulator* _simulator;

        // parseEval Cache
        vector<char> truth_iPortSize;
        char* h_eTable;
        unsigned int StartCPU;

        // parseBlock Cache
        size_t  popC,
                delC,
                addC,
                wireSer,
                simulateSize;

        // parseGate Cache
        gpu_GATE  h_gate[C_PARALLEL_LIMIT];
        tHistory* h_oWireArr[C_PARALLEL_LIMIT];
        size_t    expArray[C_PARALLEL_LIMIT][3];
        size_t    oWireSer[C_PARALLEL_LIMIT];


        // Read in counter
        size_t EvalC;
        size_t TransC;
        size_t iWireC;
        size_t oWireC;
        size_t AssignedC;
        size_t BlockC;
        size_t gateC;

        size_t lineCounter;
        size_t Gcounter;
        vector<sWire*> toBeDel;
        sWire* swire;
    public:
        interParser(Simulator* sim) 
            :EvalC(0), TransC(0), iWireC(0), oWireC(0), AssignedC(0), BlockC(0), _simulator(sim)
        { 
            gateC = C_PARALLEL_LIMIT;
        }
        ~interParser() {}

        WireMgr* getWireMgr() const { return _wMgr; }
        GateMgr* getGateMgr() const { return _gMgr; }
        EvalMgr* getEvalMgr() const { return _eMgr; }

        char* parseHeader(char*);
        char* parseInst  (char*, SAIFprinter*);

        void parseInit  (char*&, size_t&);
        void parseEval  (char*&, size_t&);
        void parseIWire (char*&, size_t&);
        void parseOWire (char*&, size_t&);
        void parseAssign(char*&, size_t&);
        void parseBlock (char*&, size_t&);
        void parseGate  (char*&, size_t&, bool=true);

        char* jumpBlock (char*);

        inline const size_t getTransC() const { return TransC; }
};

#endif


////////////////////////////////////////////////////////////////////////////////
// FILE 19/30: vcdParser.cpp
// RELATIVE PATH: parser/vcdParser.cpp
////////////////////////////////////////////////////////////////////////////////

#include "vcdParser.h"

// #include <thread>
// using std::thread;
using std::make_pair;

#define TDLIMIT 10000

char const vcdParser::timeDecl[] = "$timescale";
char const vcdParser::moduleDecl[] = "$scope";
char const vcdParser::endmodDecl[] = "$upscope";
char const vcdParser::varDecl[] = "$var";
char const vcdParser::initDecl[] = "$dumpvars";
char const vcdParser::endDecl[] = "$end";
string const vcdParser::SAIFmodDecl = "(INSTANCE ";

void 
vcdParser::parseAll(char* c) {
    parseHeader(c);
    while (*c != '\0') {
        if (parseTimeblock(c)) return;
    }
}

void 
vcdParser::parseTimescale(char*& c) {
    c = jump(c); // Jump timescale declaration

    ++c; // Jump 1
    short t = 1;
    while (!(*c - '0')) { t = t*10; ++c;}

    switch ((*c)) {
        case 'f' : timescale = 10e-3; break;
        case 'p' : timescale = 1;     break;
        case 'n' : timescale = 10e3;  break;
        case 'u' : timescale = 10e6;  break;
        case 'm' : timescale = 10e9;  break;
        case 's' : timescale = 10e12; break;
        default: timescale = 1; break;
    }
}

void 
vcdParser::parseVar(char*& c, size_t s) {
    size_t  size;
    string  name,
            symbol;
    while (s) {
        c = jump(c, 2); // jump "$var wire"
        size   = getSizeT(c);
        symbol = getString(c);
        name   = getString(c);
        if (size > 1) c = jump(c); // jump slice

        symbolMapper.insert(make_pair(symbol, _wMgr->getWire(name)));
        c = jump(c); // jump "$end"

        --s;
    }

}

void 
vcdParser::parseHeader(char*& c) {
    char* mName;
    while(!myCmp(c, timeDecl, 3)) c = jump(c);
    parseTimescale(c);

    while (!myCmp(c, moduleDecl, 3)) c = jump(c);

    while (!myCmp(c, varDecl, 3)) {
        mName = jump(c,2);
        ++modCounter;
        SAIFmoduleName.append(SAIFmodDecl + getString(mName) + '\n');
        modHeader.append(getString(c, 4) + '\n');
    }
    while (!myCmp(c, endmodDecl, 3)) parseVar(c, 1);
    while (!myCmp(c, initDecl, 3)) endHeader.append(getString(c)+'\n');
    endHeader.append(getString(c)+'\n');
    while (!myCmp(c, endDecl, 3)) parseDump(c, 0, 1);
    c = jump(c); // jump $end
    ++c;
}

void 
vcdParser::parseDump(char*& c, tUnit t, size_t s) {
    char* val;
    string symbol;
    while (s) {
        val = c;
        if (*c != 'b') {
            ++c; //jump val
        }
        else {
            c = jump(c); // jump val
            ++val;
        }

        symbol = getString(c);
        symbolMapper.find(symbol)->second->addSignal(val, t);
        --s;
    }
}

void 
vcdParser::parseDumpM(string symbol, char* val, tUnit t) {
    symbolMapper.find(symbol)->second->addSignal(val, t);
}

bool 
vcdParser::parseTimeblock(char*& c) {
    tUnit time = getULL(c, 0);
    if (time > dumpOff)
        return true;

    while (*c != '#' && *c != '\0') {
        parseDump(c, time);
    }

    if (*c != '\0') ++c;
    return false;

}


////////////////////////////////////////////////////////////////////////////////
// FILE 20/30: vcdParser.h
// RELATIVE PATH: parser/vcdParser.h
////////////////////////////////////////////////////////////////////////////////

#ifndef VCDPARSER_H
#define VCDPARSER_H

#include "WireMgr.h"
#include "getChar.h"

class vcdParser {
    private:
        WireMgr* _wMgr;
        unordered_map<string, Wire*> symbolMapper;
        tUnit dumpOff;

        string modHeader;
        string endHeader;
        string SAIFmoduleName;
        short  modCounter;
        double timescale;


        const static char    timeDecl[];
        const static char    moduleDecl[];
        const static char    endmodDecl[];
        const static char    varDecl[];
        const static char    initDecl[];
        const static char    endDecl[];

        const static string  SAIFmodDecl;
        // Need max delay of netlist to decided where to stop parsing waveform

    public:
        vcdParser(WireMgr* mgr, tUnit off): _wMgr(mgr), modCounter(0), dumpOff(off) {}
        ~vcdParser(){}

        inline string& getModHeader () { return modHeader;     }
        inline string& getEndHeader () { return endHeader;     }
        inline string& getSAFIHeader() { return SAIFmoduleName;}
        inline short&  getModCounter() { return modCounter;    }

        void parseAll      (char*);
        void parseTimescale(char*&);
        void parseHeader   (char*&);
        void parseVar      (char*&, size_t=1);
        void parseDump     (char*&, tUnit, size_t=1);
        void parseDumpM    (string, char*, tUnit);
        bool parseTimeblock(char*&);
};

#endif


////////////////////////////////////////////////////////////////////////////////
// FILE 21/30: Simulator.cu
// RELATIVE PATH: sim/Simulator.cu
////////////////////////////////////////////////////////////////////////////////

#include "Simulator.h"
#include "util.h"
#include <climits>
#include <chrono>
#include <thread>
using std::thread;

#include <stdio.h>

#ifdef GPU_DEBUG
#include <cmath>

void printEvalTable(char *h_eTable, size_t eSize) {
  char inLen;
  size_t tHeader;
  for (size_t i = 0; i < eSize; ++i) {
    tHeader = i * TRUTH_SIZE;
    inLen = h_eTable[tHeader + TRUTH_SIZE - 1];

    cout << (size_t)(h_eTable[tHeader + TRUTH_SIZE - 1]) << ' ';
    for (size_t j = 0; j < short(pow(4, inLen)); ++j)
      cout << (short)((h_eTable[tHeader + (j >> 2)] >> (2 * (j & 3))) & 3);
    cout << endl;
  }
}

void Simulator::checkEvalMgr(char *d_eTableMgr, size_t eSize) {
  char *h_eTableMgr = new char[TRUTH_SIZE * eSize];
  cudaMemcpy(h_eTableMgr, d_eTableMgr, sizeof(char) * TRUTH_SIZE * eSize,
             cudaMemcpyDeviceToHost);
  printEvalTable(h_eTableMgr, eSize);
  delete[] h_eTableMgr;
}

void printTransTable(Event *table, size_t size) {
  for (size_t i = 0; i < size; ++i) {
    cout << table[i].t << ' ' << (short)table[i].v << endl;
  }
}

void Simulator::checkTrans(size_t wireSer, size_t size) {
  Event *d_tHis = d_wireMapper[wireSer];
  Event *h_tHis = new Event[size];
  cudaMemcpy(h_tHis, d_tHis, sizeof(Event) * size, cudaMemcpyDeviceToHost);
  cout << wireSer << ": " << endl;
  printTransTable(h_tHis, size);
  delete[] h_tHis;
}

void printGate(gpu_GATE *gate) {
  cout << "funcSer: " << gate->funcSer << endl;
  for (size_t i = 0; i < MAX_INPUT_PORT; ++i)
    cout << gate->iPort[i] << ' ';
  for (size_t i = 0; i < MAX_DTABLE; ++i)
    cout << gate->dTable[i] << ' ';
  cout << endl;
}

void Simulator::checkGate(gpu_GATE *d_gate) {
  gpu_GATE *h_gate = new gpu_GATE;
  cudaMemcpy(h_gate, d_gate, sizeof(gpu_GATE), cudaMemcpyDeviceToHost);
  printGate(h_gate);
  delete h_gate;
}

void printWireMapper(unordered_map<size_t, Event *> &WireMapper) {
  for (auto &d : WireMapper)
    cout << d.first << ' ' << d.second << endl;
}

#endif

Simulator::Simulator(tUnit off) : dumpOff(off) {
  cudaMalloc((void**)&d_overflow, sizeof(bool) * C_PARALLEL_LIMIT);
  cudaMalloc((void**)&d_oHisSize, sizeof(size_t) * C_PARALLEL_LIMIT);
  cudaMalloc((void**)&d_oHisMax, sizeof(size_t) * C_PARALLEL_LIMIT);
  cudaMalloc((void**)&d_oHisArr, sizeof(Event *) * C_PARALLEL_LIMIT);
  cudaMalloc((void**)&d_gateMgr, sizeof(gpu_GATE) * C_PARALLEL_LIMIT);
}

void Simulator::addEvalMgr(char *h_eTableMgr, size_t eSize) {
  cudaMalloc((void**)&d_eTableMgr, sizeof(char) * TRUTH_SIZE * eSize);
  cudaMemcpy(d_eTableMgr, h_eTableMgr, sizeof(char) * TRUTH_SIZE * eSize,
             cudaMemcpyHostToDevice);
#ifdef GPU_DEBUG
  // checkEvalMgr(d_eTableMgr, eSize);
#endif
}

void Simulator::addTrans(tHistory *trans, size_t &wireSer) {
  trans->push_end();
  cudaMalloc((void**)&d_HisTmp, sizeof(Event) * trans->size());
  cudaMemcpy(d_HisTmp, &(trans->front()), sizeof(Event) * trans->size(),
             cudaMemcpyHostToDevice);
  d_wireMapper.insert(make_pair(wireSer, d_HisTmp));
#ifdef GPU_DEBUG
  // checkTrans(wireSer, trans->size());
#endif
}

Event *Simulator::getTrans(size_t &wireSer) { return d_wireMapper[wireSer]; }

void Simulator::popTrans(size_t &wireSer) {
  cudaFree(d_wireMapper[wireSer]);
  d_wireMapper.erase(wireSer);
}

void Simulator::addGateMgr(gpu_GATE *h_gateMgr, size_t &simSize) {
  parallelSize = simSize;
  cudaMemcpy(d_gateMgr, h_gateMgr, sizeof(gpu_GATE) * simSize,
             cudaMemcpyHostToDevice);
#ifdef GPU_DEBUG
  printWireMapper(d_wireMapper);
  for (size_t i = 0; i < parallelSize; ++i) {
    checkGate(d_gateMgr + i);
  }
#endif
}

__global__ void simulateParallel(bool *overflow, const gpu_GATE *gateMgr,
                                 Event **oHisArr, const size_t *oHisMaxSize,
                                 size_t *oHisSize, const char *eTableMgr,
                                 size_t SimLimit, tUnit dumpOff) {
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid > SimLimit - 1)
    return;

  // Gate info
  size_t maxSize = oHisMaxSize[gid], currSize;
  const char *eTable = eTableMgr + gateMgr[gid].funcSer * TRUTH_SIZE;
  int8_t inLen = *(eTable + TRUTH_SIZE - 1);

  // Simulation cache
  Event *iPort[MAX_INPUT_PORT];
  Event *oPort = oHisArr[gid];

  tUnit currTime = -1, iTnext[MAX_INPUT_PORT] = {0};
  bool isInit = true;

  dUnit delay = -1, d;

  int16_t iVcurr = 0, iVprev = 0;

  int8_t oVcurr = 0, oVprev, i, iFrom, iTo, delayIdx;

  overflow[gid] = false;
  // Init first input pattern and first trans time
  for (i = 0; i < inLen; i++) {
    iPort[i] = gateMgr[gid].iPort[i];
    iVprev = iVprev << 2;
    iVprev |= iPort[i]->v;
    iTnext[i] = (iPort[i] + 1)->t;

    isInit = (iPort[i]->t > 0) ? false : isInit;
    currTime = (iTnext[i] < currTime) ? iTnext[i] : currTime;
  }

  // Init not simulated gate
  if (isInit) {
    currSize = 1;
    oPort[0] = {0, valueX};
    oVprev = valueX;
  } else {
    currSize = oHisSize[gid];
    oVprev = oPort[currSize - 1].v;
  }

  // Drop from full simulated gate
  if (currTime == (tUnit)-1 || currTime > dumpOff) {
    if (oPort[currSize - 1].t != (tUnit)-1) {
      oPort[currSize] = {(tUnit)-1, valueZ};
      oHisSize[gid] = currSize + 1;
    }
    return;
  }

  // Simulation loop
  while (currTime != (tUnit)-1 && currTime <= dumpOff) {
    // Update newly coming input pattern and corresponding output
    for (i = 0; i < inLen; ++i) {
      if (iTnext[i] == currTime) {
        ++iPort[i];
        iTnext[i] = (iPort[i] + 1)->t;
      }
      iVcurr = iVcurr << 2;
      iVcurr |= iPort[i]->v;
    }

    // Get new output value
    oVcurr = (eTable[iVcurr >> 2] >> ((iVcurr & 3) * 2)) & 3;

    // Trigger edge at output
    if (oVcurr != oVprev) {
      // Get minimum delay and next output trans time
      switch (oVprev << 2 | oVcurr) {
      case 1:
        delayIdx = 0;
        break; // 01
      case 4:
        delayIdx = 1;
        break; // 10
      case 2:
        delayIdx = 2;
        break; // 0X
      case 9:
        delayIdx = 3;
        break; // X1
      case 6:
        delayIdx = 4;
        break; // 1X
      case 8:
        delayIdx = 5;
        break; // X0
      }

      for (i = 0; i < inLen; ++i) {
        iTo = (iVcurr >> ((inLen - i - 1) << 1)) & 3,
        iFrom = (iVprev >> ((inLen - i - 1) << 1)) & 3;
        if (iTo != iFrom) {
          d = (iFrom == 1 || iTo == 0)
                  ? gateMgr[gid].dTable[MAX_DTUPLE * i + delayIdx + 6]
                  : gateMgr[gid].dTable[MAX_DTUPLE * i + delayIdx];

          delay = (d < delay) ? d : delay;
        }
      }

      currTime += delay;

      // Pop out late transtion
      while (currSize && oPort[currSize - 1].t >= currTime) {
        --currSize;
      }

      // Push back new output transtion
      if (!currSize || oPort[currSize - 1].v != oVcurr) {
        oPort[currSize] = {currTime, oVcurr};
        ++currSize;

        // Overflow
        if (currSize == maxSize) {
          overflow[gid] = true;
          oHisSize[gid] = currSize;
          return;
        }
      }
    }

    // Re-init cache
    iVprev = iVcurr;
    oVprev = oVcurr;
    iVcurr = 0;
    oVcurr = 0;
    currTime = -1;
    delay = -1;

    // Find next trans time
    for (i = 0; i < inLen; ++i) {
      currTime = (iTnext[i] < currTime) ? iTnext[i] : currTime;
    }
  }
  oPort[currSize] = {(tUnit)-1, valueZ};
  oHisSize[gid] = currSize + 1;
}

void Simulator::simulateBlock(tHistory **h_oWireArr, size_t *oWireSer,
                              size_t expArr[][3]) {
  bool finish;
  // Determine grid size
  size_t gridSize = (parallelSize + C_THREAD_LIMIT - 1) / C_THREAD_LIMIT;
#ifdef GPU_DEBUG
  cout << "Grid size " << gridSize << endl;
#endif
  // Allocate new output tHis mem in GPU
  for (size_t i = 0; i < parallelSize; ++i) {
    h_oHisMax[i] = expArr[i][0];
    cudaMalloc((void**)&d_HisTmp, sizeof(Event) * h_oHisMax[i]);
    h_oHisArr[i] = d_HisTmp;
  }

  auto start = std::chrono::steady_clock::now();

  size_t loop = 1;
  do {
    finish = true;
    // Copy output address
    cudaMemcpy(d_oHisArr, h_oHisArr, sizeof(Event *) * parallelSize,
               cudaMemcpyHostToDevice);

    // Copy Max Ouput size
    cudaMemcpy(d_oHisMax, h_oHisMax, sizeof(size_t) * parallelSize,
               cudaMemcpyHostToDevice);

    // Simulate
    simulateParallel<<<gridSize, C_THREAD_LIMIT>>>(
        d_overflow, d_gateMgr, d_oHisArr, d_oHisMax, d_oHisSize, d_eTableMgr,
        parallelSize, dumpOff);

    // Copy overflow flag
    cudaMemcpy(h_overflow, d_overflow, sizeof(bool) * parallelSize,
               cudaMemcpyDeviceToHost);

    // Handle overflow
    size_t n_oHisSize;
    for (size_t i = 0; i < parallelSize; ++i) {
      if (h_overflow[i]) {
        n_oHisSize = h_oHisMax[i] + expArr[i][loop % 3];

        cudaMalloc((void**)&d_HisTmp, sizeof(Event) * n_oHisSize);
        cudaMemcpy(d_HisTmp, h_oHisArr[i], sizeof(Event) * h_oHisMax[i],
                   cudaMemcpyDeviceToDevice);

        cudaFree(h_oHisArr[i]);
        h_oHisArr[i] = d_HisTmp;
        h_oHisMax[i] = n_oHisSize;
        finish = false;
      }
    }
    loop++;
#ifdef GPU_DEBUG
    cout << "Done loop " << loop << endl;
#endif
  } while (!finish);

  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Total simulation time of %zu loops: %f (s)\n", loop, time * 1e-9f);

  // Copy back output tHis
  cudaMemcpy(h_oHisSize, d_oHisSize, sizeof(size_t) * parallelSize,
             cudaMemcpyDeviceToHost);

  for (size_t i = 0; i < parallelSize; ++i) {
    h_oWireArr[i]->resize(h_oHisSize[i]);
    cudaMemcpy(h_oWireArr[i]->getHis(), h_oHisArr[i],
               sizeof(Event) * h_oHisSize[i], cudaMemcpyDeviceToHost);
    d_wireMapper.insert(make_pair(oWireSer[i], h_oHisArr[i]));
  }
}

void Simulator::simulate(Gate *g) {
  // Gate info
  vector<tHistory *> tList = g->getPortTable();
  const tTable *truthtable = g->getTruthTable();
  const dTable *delaytable = g->getDelayTable();
  size_t inLen = g->getInputSize(), delayIdx;

  // Simulation cache
  short iVcurr = 0, iVprev = 0;
  char oVcurr = tList[inLen]->getValue(0), oVprev = valueX, iFrom, iTo;
  size_t i;
  vector<size_t> iSize(inLen, 0), iHead(inLen, 0);
  vector<tUnit> iTnext(inLen, 0);
  tUnit currTime = -1, delay = -1, d;

  // Init input port trans len and first input pattern
  for (i = 0; i < inLen; i++) {
    iVprev = iVprev << 2;
    iVprev |= tList[i]->getValue(0);
    iSize[i] = tList[i]->size();
  }

  // Find first trans time
  for (i = 0; i < inLen; ++i) {
    if (1 < iSize[i]) {
      iTnext[i] = tList[i]->getTime(1);
      if (iTnext[i] < currTime)
        currTime = iTnext[i];
    }
  }

  // Simulation loop
  while (currTime != (tUnit)-1 && currTime <= dumpOff) {
    // Update newly coming input pattern and corresponding output
    for (i = 0; i < inLen; ++i) {
      if (iHead[i] + 1 < iSize[i]) {
        if (iTnext[i] == currTime)
          ++iHead[i];
      }

      iVcurr = iVcurr << 2;
      iVcurr |= tList[i]->getValue(iHead[i]);
    }

    oVcurr = truthtable->get(iVcurr);

    // Push back output port
    if (oVcurr != oVprev) {
      // Get minimum delay and next trans time
      switch (oVprev << 2 | oVcurr) {
      case 1:
        delayIdx = 0;
        break; // 01
      case 4:
        delayIdx = 1;
        break; // 10
      case 2:
        delayIdx = 2;
        break; // 0X
      case 9:
        delayIdx = 3;
        break; // X1
      case 6:
        delayIdx = 4;
        break; // 1X
      case 8:
        delayIdx = 5;
        break; // X0
      }

      for (i = 0; i < inLen; ++i) {
        iTo = (iVcurr >> ((inLen - i - 1) << 1)) & 3,
        iFrom = (iVprev >> ((inLen - i - 1) << 1)) & 3;
        if ((iTo) != (iFrom)) {
          d = (iFrom == 1 || iTo == 0)
                  ? (*(delaytable + (MAX_DTUPLE * i) + delayIdx + 6))
                  : // negedge
                  (*(delaytable + (MAX_DTUPLE * i) + delayIdx));

          if (d < delay)
            delay = d;
        }
      }
      currTime += delay;

      tList[inLen]->push_back(currTime, oVcurr);
    }

    // Update cache
    iVprev = iVcurr;
    oVprev = oVcurr;
    iVcurr = 0;
    oVcurr = 0;
    currTime = delay = -1;

    // Find next trans time
    for (i = 0; i < inLen; ++i) {
      if (iHead[i] + 1 < iSize[i]) {
        iTnext[i] = tList[i]->getTime(iHead[i] + 1);
        if (iTnext[i] < currTime)
          currTime = iTnext[i];
      }
    }
  }
}

void Simulator::simulateBlock(vector<Gate *> &gl) {
  vector<thread> threads;

  for (auto g : gl) {
    threads.push_back(thread(&Simulator::simulate, this, g));
  }

  for (size_t i = 0; i < threads.size(); ++i) {
    threads[i].join();
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 22/30: Simulator.h
// RELATIVE PATH: sim/Simulator.h
////////////////////////////////////////////////////////////////////////////////

#ifndef SIMULATOR_H
#define SIMULATOR_H

#include "Gate.h"

#include <cuda_runtime.h>
#include <unordered_map>
using std::make_pair;
using std::unordered_map;

#define TRUTH_SIZE 1025
#define C_THREAD_LIMIT 32

const size_t C_PARALLEL_LIMIT = 10000;

typedef struct {
  size_t funcSer;
  Event *iPort[MAX_INPUT_PORT];
  dUnit dTable[MAX_DTABLE];
} gpu_GATE;

class Simulator {
private:
  tUnit dumpOff;

  size_t parallelSize;

  char *d_eTableMgr;
  gpu_GATE *d_gateMgr;

  bool h_overflow[C_PARALLEL_LIMIT];
  bool *d_overflow;

  size_t h_oHisSize[C_PARALLEL_LIMIT];
  size_t *d_oHisSize;

  size_t h_oHisMax[C_PARALLEL_LIMIT];
  size_t *d_oHisMax;

  Event *h_oHisArr[C_PARALLEL_LIMIT];
  Event **d_oHisArr;

  unordered_map<size_t, Event *> d_wireMapper;
  // Temp cache
  Event *d_HisTmp;

public:
  Simulator(tUnit);
  ~Simulator() {}

  void addEvalMgr(char *, size_t);
  void addTrans(tHistory *, size_t &);
  Event *getTrans(size_t &);
  void popTrans(size_t &);
  void addGateMgr(gpu_GATE *, size_t &);
  void simulateBlock(tHistory **, size_t *, size_t[][3]);
  void cleanGPU() {
    cudaFree(d_overflow);
    cudaFree(d_eTableMgr);
    cudaFree(d_oHisSize);
    cudaFree(d_oHisArr);
    cudaFree(d_oHisMax);
    cudaFree(d_gateMgr);
    for (auto &pair : d_wireMapper) {
      cudaFree(pair.second);
    }
  }

  void simulate(Gate *);
  void simulateBlock(vector<Gate *> &);

#ifdef GPU_DEBUG
  void checkEvalMgr(char *, size_t);
  void checkTrans(size_t, size_t);
  void checkGate(gpu_GATE *);
#endif
};

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 23/30: util.cpp
// RELATIVE PATH: util/util.cpp
////////////////////////////////////////////////////////////////////////////////

#include "util.h"

char 
vEncoder(char c) {
	switch (c)
	{
		case '0': return value0; break;
		case '1': return value1; break;
		case 'x': return valueX; break;
		case 'z': return valueZ; break;
		default : return valueZ; break;
	}
}

char 
vDecoder(char c) {
	switch (c)
	{
		case value0: return '0'; break;
		case value1: return '1'; break;
		case valueX: return 'x'; break;
		case valueZ: return 'z'; break;
		default    : return 'z'; break;
	}
}


////////////////////////////////////////////////////////////////////////////////
// FILE 24/30: util.h
// RELATIVE PATH: util/util.h
////////////////////////////////////////////////////////////////////////////////

#ifndef UTIL_H
#define UTIL_H

#ifdef DEBUG
#define GATE_DEBUG
#endif

#ifdef GATE_DEBUG
#define TRUTH_DEBUG
#define DELAY_DEBUG
#endif

#ifdef TRUTH_DEBUG
#define DEBUG_LIB
#endif

#ifdef GPU_DEBUG
#define DEBUG_LIB
#endif

#ifdef DELAY_DEBUG
#define DEBUG_LIB
#define PRINTBLOCK 6
#endif
#ifdef TIME
#define DEBUG_LIB
#include <time.h>
static time_t startTimer, endTimer;
#define timer(h, c)               \
startTimer = time(0);             \
c;                                \
endTimer   = time(0);             \
cout << h << " runtime: "         \
    << endTimer - startTimer << " s" << endl
#else
#define timer(h, c) c
#endif


#ifdef DEBUG_LIB
#include <iostream>
#include <iomanip>
#include <cassert>
using std::cout;
using std::endl;
using std::setw;
using std::left;
using std::right;
using std::ostream;
#endif




const char value0 = 0;
const char value1 = 1;
const char valueX = 2;
const char valueZ = 3;

extern char vEncoder(char);
extern char vDecoder(char);

#endif


////////////////////////////////////////////////////////////////////////////////
// FILE 25/30: Signal.cpp
// RELATIVE PATH: wave/Signal.cpp
////////////////////////////////////////////////////////////////////////////////

#include <climits>
#include "Signal.h"

const Event tHistory::dumb = {(tUnit)-1, valueZ};

void 
tHistory::push_back(tUnit t, char v) {
	while (Size && (back().t >= t)) pop_back();
	if (Size && back().v == v) return;
	History.push_back({t, v});
	Size += 1;
}

void 
tHistory::pop_back() {
	if (Size == 0) return;
	History.pop_back();
	Size -= 1;
}

const Event& 
tHistory::operator[](const size_t i) const {
    if (i >= Size)
		return dumb;
	return History[i];
}

const tUnit& 
tHistory::getTime   (const size_t i) const {
	if (i < Size) return History[i].t;
	else          return dumb.t;
}

const char& 
tHistory::getValue  (const size_t i) const {
	if (i < Size) return History[i].v;
	else          return dumb.v;
}


////////////////////////////////////////////////////////////////////////////////
// FILE 26/30: Signal.h
// RELATIVE PATH: wave/Signal.h
////////////////////////////////////////////////////////////////////////////////

#ifndef SIGNAL_H
#define SIGNAL_H

#include "util.h"

#include <cstddef>
#include <vector>
using std::vector;

#define ULL unsigned long long
typedef unsigned long long tUnit;

struct Event {
    tUnit t;
    char v;

#ifdef DEBUG_LIB
	bool operator== (const Event& e) {
		return t == e.t && v == e.v;
	}
#endif
};
typedef vector<Event> EventList;

typedef class TransitionHistory {
	private:
		EventList History;
		size_t Size;
		const static Event dumb;
		bool deleted;

	public:
		TransitionHistory(): History(), Size(0), deleted(false) {
			History.reserve(64);
			this->push_back(0, valueX);
		};

		void push_back (tUnit, char);
		void pop_back  ();

		const Event& operator[] (const size_t) const;
		const tUnit& getTime    (const size_t) const;
		const char&  getValue   (const size_t) const;

		inline const size_t& size () const { return Size; }
		inline       void clear()       { EventList().swap(History); Size = 0; deleted = true; }
		inline       void resize(size_t &s){ History.clear(); Size = s; History.resize(s); }
		inline const bool isDeleted()   { return deleted; }
		inline 		 void push_end()    { if ( History.back().t == (tUnit)-1 ) return ; History.push_back(dumb); ++Size; }

		inline const Event& front() { return History[0]; }
		inline       Event* getHis() { return &History.front(); }
		inline const Event& back () { return History.back(); }
		inline EventList::iterator begin() { return History.begin(); }
		inline EventList::iterator end  () { return History.end();   }

} tHistory;

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 27/30: Wire.cpp
// RELATIVE PATH: wave/Wire.cpp
////////////////////////////////////////////////////////////////////////////////

#include "Wire.h"
#include <algorithm>

void 
sWire::addSignal(char* c, tUnit time) {
    His->push_back(time, vEncoder(*c));
}


void 
mWire::addSignal(char* c, tUnit time) {
    char extend = vEncoder((*c=='1')?'0':*c);
    size_t s = 0;
    while (*(c+s) != ' ') ++s;

    unsigned short ei = 0;
    for (;ei<Size-s;++ei)
        HisList[ei]->push_back(time, extend);
    for (;ei<Size;++c, ++ei)
        HisList[ei]->push_back(time, vEncoder(*c));
}


////////////////////////////////////////////////////////////////////////////////
// FILE 28/30: Wire.h
// RELATIVE PATH: wave/Wire.h
////////////////////////////////////////////////////////////////////////////////

#ifndef Wire_H
#define Wire_H

#include <string>
using std::string;
using std::to_string;

#include "Signal.h"
#include "util.h"

class Wire {
	protected:
		string Name;
		size_t Size;

	public:
		Wire(string name, size_t size)
			:Name(name), Size(size) {};

		inline const string& getName  () const { return Name; }
		inline const size_t& getSize  () const { return Size; }
#ifdef DEBUG
		friend ostream& operator<<(ostream& os, Wire& wire) {
			os << "Wire: " << wire.Name << " Width: " << wire.Size << endl;
			return os;
		}
#endif
	virtual inline string getDecl  () = 0;
	virtual void   addSignal(char*, tUnit) = 0;
};

typedef 
class singleWire: public Wire {
	private:
		tHistory* His;

	public:
		singleWire(string name, size_t s, tHistory* t)
			:Wire(name, s), His(t) { }


		inline 	tHistory* getHis() const { return His; }
		inline  void      remove() 		 { His->clear(); }
		inline  string    getDecl()      { return Name; }

		void addSignal (char*, tUnit);
} sWire;


typedef 
class multipleWire: public Wire {
	private:
		vector<tHistory*> HisList;
		size_t msb, lsb;

	public:
		multipleWire(string name, size_t s, size_t m, size_t l)
			: Wire(name, s), msb(m), lsb(l) { HisList.resize(s); }
		inline void      push(size_t i, tHistory* his) { HisList[i] = his; }
		inline tHistory* operator[](int index) const { return HisList[index]; }
		inline size_t 	 getMsb() { return msb; }
		inline size_t 	 getLsb() { return lsb; }

		void   addSignal(char*, tUnit);
		inline string getDecl() { return Name + " [" + to_string(msb) + ':' + to_string(lsb) + ']'; }
} mWire;

#endif


////////////////////////////////////////////////////////////////////////////////
// FILE 29/30: WireMgr.cpp
// RELATIVE PATH: wave/WireMgr.cpp
////////////////////////////////////////////////////////////////////////////////

#include "WireMgr.h"
using std::make_pair;

void 
WireMgr::addsWire(string& name, size_t size, size_t serial, bool isInput) {
	sWire* wire = new sWire(name, 1, TransList[serial]);
	if (isInput) {
		nameMapper.insert(make_pair(name, (Wire*)wire));
	}
	WireList.push_back((Wire*)wire);
	sWireList.push_back(wire);
}

void 
WireMgr::addmWire(string& name, size_t size, size_t serial, size_t msb, size_t lsb, bool isInput) {
	mWire* wire = new mWire(name, size, msb, lsb);
	sWire* swire;

	for (size_t i=0;i<size;++i) {
		wire->push(i, TransList[i+serial]);
		swire = new sWire(name +"\\[" + to_string(msb>lsb?msb-i:msb+i) + "\\]", 1, TransList[i+serial]);
		sWireList.push_back(swire);
	}

	if (isInput) {
		nameMapper.insert(make_pair(name, (Wire*)wire));
	}
	WireList.push_back((Wire*)wire);
}

void 
WireMgr::connectWire(size_t l, size_t r) {
	if (r > 3) {
		delete TransList[l-4];
		TransList[l-4] = TransList[r-4];
	}
	else {
		TransList[l-4]->push_back(0, r);
	}
}



////////////////////////////////////////////////////////////////////////////////
// FILE 30/30: WireMgr.h
// RELATIVE PATH: wave/WireMgr.h
////////////////////////////////////////////////////////////////////////////////

#ifndef WIREMGR_H
#define WIREMGR_H

#include "Wire.h"

#include <unordered_map>
using std::unordered_map;


class WireMgr
{
private:
    unordered_map<string,Wire*> nameMapper;   // name -> signal *For searching the signal by name while parsing Netlist
    vector<Wire*>                 WireList;   // Contains all wire (bus and not bounded wire.)
    vector<sWire*>               sWireList;
    vector<tHistory*>            TransList;   

public:
    WireMgr(size_t ts, size_t ws)
        : nameMapper() {
            TransList.resize(ts); WireList.reserve(ws);
            for(size_t i=0;i<ts;++i) TransList[i] = new tHistory();
        }

    void addsWire    (string&, size_t, size_t, bool);
    void addmWire    (string&, size_t, size_t, size_t, size_t, bool);
    void connectWire (size_t , size_t);


    inline tHistory*     operator[] (size_t i)     const { return TransList[i-4]; }
    inline Wire*         getWire    (string& name) const { return nameMapper.find(name)->second; }
    inline vector<Wire*>& getWireList()   { return WireList; }
    inline vector<sWire*>& getsWireList() { return sWireList; }
    inline sWire* getsWire(size_t i) { return sWireList[i-4]; }

#ifdef DEBUG
    friend ostream& operator<<(ostream& os, WireMgr& mgr) {
        for(auto w: mgr.WireList)
            cout << *w;
        return os;
    }
#endif
};

#endif

