#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
#include "BinaryData.h"
using APVTS = juce::AudioProcessorValueTreeState;

struct Preset { const char* name; float comp, tone; int mode; float rev; int room; float dly; int div; };
static const Preset presets[] = {
    { "Estilo Roa",  65, 45, 1, 15, 0, 18, 2 },
    { "Voz urbana",  60, 40, 2, 15, 0, 20, 1 },
    { "Balada",      40, 30, 0, 45, 2, 15, 2 } };

static APVTS::ParameterLayout makeLayout()
{
    APVTS::ParameterLayout l;
    auto f = [&](const char* id, const char* name, float lo, float hi, float def, float skew = 1.0f) {
        l.add(std::make_unique<juce::AudioParameterFloat>(juce::ParameterID{id, 1}, name,
              juce::NormalisableRange<float>(lo, hi, 0.1f, skew), def)); };
    auto c = [&](const char* id, const char* name, juce::StringArray items, int def) {
        l.add(std::make_unique<juce::AudioParameterChoice>(juce::ParameterID{id, 1}, name, items, def)); };
    f("comp", "Compresor", 0, 100, 65);   f("tone", "Color", 0, 100, 45);
    f("rev", "Reverb", 0, 100, 15);       f("dly", "Delay", 0, 100, 18);
    c("mode", "Tipo de color", {"Calido", "Brillo", "Saturacion"}, 1);
    c("room", "Tipo de reverb", {"Placa", "Sala", "Grande"}, 0);
    c("div", "Tiempo de delay", {"1/16", "1/8", "1/4"}, 2);
    f("rlo", "Reverb corte graves", 20, 1000, 300, 0.5f);
    f("rhi", "Reverb corte agudos", 1000, 18000, 9000, 0.5f);
    f("dlo", "Delay corte graves", 20, 1000, 400, 0.5f);
    f("dhi", "Delay corte agudos", 1000, 18000, 4500, 0.5f);
    f("in", "Entrada dB", -18, 18, 0);    f("out", "Salida dB", -18, 18, 0);
    return l;
}

class Proc : public juce::AudioProcessor
{
public:
    APVTS state;
    std::atomic<float> inPeak {0}, outPeak {0};

    Proc() : AudioProcessor(BusesProperties()
                .withInput("In", juce::AudioChannelSet::stereo(), true)
                .withOutput("Out", juce::AudioChannelSet::stereo(), true)),
             state(*this, nullptr, "STATE", makeLayout()) {}

    float get(const char* id) const { return state.getRawParameterValue(id)->load(); }

    bool isBusesLayoutSupported(const BusesLayout& l) const override
    {
        auto o = l.getMainOutputChannelSet();
        return o == l.getMainInputChannelSet()
            && (o == juce::AudioChannelSet::mono() || o == juce::AudioChannelSet::stereo());
    }

    void prepareToPlay(double rate, int block) override
    {
        sr = rate;
        comp.prepare({ rate, (juce::uint32) block, 2 });
        comp.setAttack(5.0f); comp.setRelease(90.0f);
        reverb.setSampleRate(rate); reverb.reset();
        line.setSize(2, (int) (rate * 4)); line.clear(); pos = 0;
        rv.setSize(2, block); dl.setSize(2, block);
        time.reset(rate, 0.08); time.setCurrentAndTargetValue((float) (rate * 0.5));
        for (auto* bank : { hp, shelf, rlo, rhi, dlo, dhi })
            for (int i = 0; i < 2; ++i) bank[i].reset();
        lastIn = juce::Decibels::decibelsToGain(get("in"));
        lastOut = juce::Decibels::decibelsToGain(get("out"));
    }
    void releaseResources() override {}

    void processBlock(juce::AudioBuffer<float>& buf, juce::MidiBuffer&) override
    {
        juce::ScopedNoDenormals noDenormals;
        const int n = buf.getNumSamples();
        const int ch = juce::jmin(2, buf.getNumChannels());
        if (n == 0 || ch == 0) return;

        const float g = juce::Decibels::decibelsToGain(get("in"));
        buf.applyGainRamp(0, n, lastIn, g); lastIn = g;
        inPeak = buf.getMagnitude(0, n);

        const float amt = get("comp") / 100.0f, col = get("tone") / 100.0f;
        const int mode = (int) get("mode");
        comp.setThreshold(-35.0f * amt);
        comp.setRatio(1.0f + 5.0f * amt);
        const float makeup = juce::Decibels::decibelsToGain(14.0f * amt);

        const auto sc = mode == 0 ? juce::IIRCoefficients::makeLowShelf(sr, 250.0, 0.7, juce::Decibels::decibelsToGain(5.0f * col))
                      : juce::IIRCoefficients::makeHighShelf(sr, 6000.0, 0.7, juce::Decibels::decibelsToGain((mode == 1 ? 9.0f : 2.0f) * col));
        const float drive = 1.0f + col * (mode == 2 ? 5.0f : 1.0f);
        const float blend = col * (mode == 2 ? 1.0f : 0.25f);

        for (int c = 0; c < ch; ++c)
        {
            hp[c].setCoefficients(juce::IIRCoefficients::makeHighPass(sr, 80.0));
            shelf[c].setCoefficients(sc);
            auto* d = buf.getWritePointer(c);
            for (int i = 0; i < n; ++i)
            {
                float x = hp[c].processSingleSampleRaw(d[i]);
                if (amt > 0) x = comp.processSample(c, x) * makeup;
                x = shelf[c].processSingleSampleRaw(x);
                const float sat = std::tanh(drive * x) / std::sqrt(drive);
                d[i] = x + blend * (sat - x);
            }
        }

        double bpm = 120.0;
        if (auto* head = getPlayHead())
            if (auto p = head->getPosition())
                if (auto b = p->getBpm()) bpm = juce::jlimit(40.0, 300.0, *b);
        const double beats[] = { 0.25, 0.5, 1.0 };
        time.setTargetValue((float) (sr * 60.0 / bpm * beats[(int) get("div")]));

        rv.setSize(ch, n, false, false, true);
        dl.setSize(ch, n, false, false, true);
        const float send = get("dly") / 100.0f;
        const int len = line.getNumSamples();
        for (int i = 0; i < n; ++i)
        {
            float read = (float) pos - time.getNextValue();
            if (read < 0) read += (float) len;
            const int a = (int) read % len, b = (a + 1) % len;
            const float frac = read - std::floor(read);
            for (int c = 0; c < ch; ++c)
            {
                const float echo = line.getSample(c, a) * (1.0f - frac) + line.getSample(c, b) * frac;
                line.setSample(c, pos, buf.getSample(c, i) * send + echo * 0.35f);
                dl.setSample(c, i, echo);
            }
            pos = (pos + 1) % len;
        }

        const int room = (int) get("room");
        juce::Reverb::Parameters p;
        p.roomSize = room == 0 ? 0.6f : room == 1 ? 0.4f : 0.85f;
        p.damping  = room == 0 ? 0.2f : 0.5f;
        p.width = 1.0f; p.wetLevel = 0.33f; p.dryLevel = 0.0f;
        reverb.setParameters(p);
        for (int c = 0; c < ch; ++c) rv.copyFrom(c, 0, buf, c, 0, n);
        if (ch == 2) reverb.processStereo(rv.getWritePointer(0), rv.getWritePointer(1), n);
        else         reverb.processMono(rv.getWritePointer(0), n);

        const float revAmt = get("rev") / 100.0f * 0.5f;
        for (int c = 0; c < ch; ++c)
        {
            filter(rv, c, n, rlo[c], rhi[c], get("rlo"), get("rhi"));
            filter(dl, c, n, dlo[c], dhi[c], get("dlo"), get("dhi"));
            buf.addFrom(c, 0, rv, c, 0, n, revAmt);
            buf.addFrom(c, 0, dl, c, 0, n);
        }

        const float o = juce::Decibels::decibelsToGain(get("out"));
        buf.applyGainRamp(0, n, lastOut, o); lastOut = o;
        outPeak = buf.getMagnitude(0, n);
    }

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "DANIELO ROA FRESH"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 6.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}
    void getStateInformation(juce::MemoryBlock& mb) override
    {
        if (auto xml = state.copyState().createXml()) copyXmlToBinary(*xml, mb);
    }
    void setStateInformation(const void* data, int size) override
    {
        if (auto xml = getXmlFromBinary(data, size))
            state.replaceState(juce::ValueTree::fromXml(*xml));
    }

private:
    void filter(juce::AudioBuffer<float>& b, int c, int n, juce::IIRFilter& lo, juce::IIRFilter& hi, float fl, float fh)
    {
        lo.setCoefficients(juce::IIRCoefficients::makeHighPass(sr, fl));
        hi.setCoefficients(juce::IIRCoefficients::makeLowPass(sr, juce::jmin((double) fh, sr * 0.45)));
        lo.processSamples(b.getWritePointer(c), n);
        hi.processSamples(b.getWritePointer(c), n);
    }
    double sr = 44100.0;
    juce::dsp::Compressor<float> comp;
    juce::Reverb reverb;
    juce::AudioBuffer<float> line, rv, dl;
    juce::IIRFilter hp[2], shelf[2], rlo[2], rhi[2], dlo[2], dhi[2];
    juce::SmoothedValue<float> time;
    int pos = 0;
    float lastIn = 1, lastOut = 1;
};

static const juce::Colour amber(0xffd6248f);

struct Look : juce::LookAndFeel_V4
{
    void drawRotarySlider(juce::Graphics& g, int x, int y, int w, int h, float pos,
                          float a0, float a1, juce::Slider&) override
    {
        const float r = (float) juce::jmin(w, h) * 0.5f - 6.0f;
        const float cx = (float) x + (float) w * 0.5f, cy = (float) y + (float) h * 0.5f;
        const float a = a0 + pos * (a1 - a0);
        juce::Path back, value;
        back.addCentredArc(cx, cy, r, r, 0, a0, a1, true);
        value.addCentredArc(cx, cy, r, r, 0, a0, a, true);
        g.setColour(juce::Colour(0xff121316)); g.strokePath(back, juce::PathStrokeType(5.0f));
        g.setColour(amber); g.strokePath(value, juce::PathStrokeType(5.0f));
        const float k = r - 8.0f;
        g.setColour(juce::Colour(0x99000000)); g.fillEllipse(cx - k, cy - k + 4, k * 2, k * 2);
        g.setGradientFill({ juce::Colour(0xff8b8f97), cx, cy - k, juce::Colour(0xff25272c), cx, cy + k, false });
        g.fillEllipse(cx - k, cy - k, k * 2, k * 2);
        g.setColour(juce::Colour(0xff34363c)); g.fillEllipse(cx - k + 4, cy - k + 4, k * 2 - 8, k * 2 - 8);
        g.setColour(amber);
        g.drawLine(cx + std::sin(a) * k * 0.35f, cy - std::cos(a) * k * 0.35f,
                   cx + std::sin(a) * (k - 6), cy - std::cos(a) * (k - 6), 3.5f);
    }
};

class Editor : public juce::AudioProcessorEditor, private juce::Timer
{
public:
    explicit Editor(Proc& pr) : AudioProcessorEditor(pr), proc(pr)
    {
        look.setColour(juce::Slider::rotarySliderFillColourId, juce::Colour(0xffd6248f));
        look.setColour(juce::Slider::rotarySliderOutlineColourId, juce::Colour(0xff121316));
        look.setColour(juce::Slider::thumbColourId, juce::Colour(0xffffffff));
        look.setColour(juce::Slider::trackColourId, juce::Colour(0xffd6248f));
        look.setColour(juce::ComboBox::backgroundColourId, juce::Colour(0xff0c0b0f));
        setLookAndFeel(&look);

        const char* knobIds[] = { "comp", "tone", "rev", "dly" };
        for (int i = 0; i < 4; ++i) add(knobs[i], knobIds[i], true);
        const char* ids[] = { "rlo", "rhi", "dlo", "dhi", "in", "out" };
        for (int i = 0; i < 6; ++i) add(bars[i], ids[i], false);

        const char* choiceIds[] = { "mode", "room", "div" };
        for (int i = 0; i < 3; ++i)
        {
            auto* param = dynamic_cast<juce::AudioParameterChoice*>(proc.state.getParameter(choiceIds[i]));
            boxes[i].addItemList(param->choices, 1);
            addAndMakeVisible(boxes[i]);
            boxAtt[i] = std::make_unique<APVTS::ComboBoxAttachment>(proc.state, choiceIds[i], boxes[i]);
        }
        for (int i = 0; i < 3; ++i) preset.addItem(presets[i].name, i + 1);
        preset.setTextWhenNothingSelected("Preajustes");
        preset.onChange = [this] {
            const int i = preset.getSelectedItemIndex();
            if (i < 0) return;
            const auto& s = presets[i];
            set("comp", s.comp); set("tone", s.tone); set("mode", (float) s.mode);
            set("rev", s.rev); set("room", (float) s.room); set("dly", s.dly); set("div", (float) s.div);
        };
        addAndMakeVisible(preset);
        setSize(724, 490);
        startTimerHz(30);
    }
    ~Editor() override { setLookAndFeel(nullptr); }

    void paint(juce::Graphics& g) override
    {
        const auto photo = juce::ImageCache::getFromMemory(BinaryData::fondo_jpg, BinaryData::fondo_jpgSize);
        g.drawImage(photo, getLocalBounds().toFloat(), juce::RectanglePlacement::fillDestination);
        g.fillAll(juce::Colour(0x40000000));
        g.setColour(juce::Colour(0xaa000000));
        g.fillRoundedRectangle(8, 8, 400, 56, 10);
        g.setColour(amber);
        g.fillRoundedRectangle(16, 14, 44, 44, 10);
        g.setColour(juce::Colour(0xff0c0b0f));
        const float wave[] = { 10, 22, 32, 18, 8 };
        for (int i = 0; i < 5; ++i)
            g.fillRoundedRectangle(23.0f + i * 6.5f, 36.0f - wave[i] / 2, 4, wave[i], 2);
        g.setFont(juce::FontOptions(28.0f, juce::Font::bold));
        g.setColour(juce::Colours::white); g.drawText("DANIELO", 72, 18, 140, 36, juce::Justification::centredLeft);
        g.setColour(amber);                g.drawText("ROA FRESH", 208, 18, 200, 36, juce::Justification::centredLeft);

        const char* titles[] = { "COMPRESOR", "COLOR", "REVERB", "DELAY" };
        for (int i = 0; i < 4; ++i)
        {
            const int x = 16 + (i % 2) * 308, y = 72 + (i / 2) * 208;
            g.setColour(juce::Colour(0x800c0b0f));
            g.fillRoundedRectangle((float) x, (float) y, 300, 200, 10);
            g.setColour(juce::Colour(0x30ffffff));
            g.drawRoundedRectangle((float) x, (float) y, 300, 200, 10, 1);
            g.setColour(amber);
            g.setFont(juce::FontOptions(14.0f, juce::Font::bold));
            g.drawText(titles[i], x + 14, y + 10, 200, 18, juce::Justification::centredLeft);
        }
        g.setColour(juce::Colours::lightgrey);
        g.setFont(juce::FontOptions(11.0f));
        for (int x : { 172, 480 })
        {
            g.drawText("Corte graves", x, 362, 128, 14, juce::Justification::centred);
            g.drawText("Corte agudos", x, 412, 128, 14, juce::Justification::centred);
        }
        g.setColour(juce::Colour(0x99000000));
        g.fillRoundedRectangle(636, 70, 80, 410, 8);
        g.setColour(juce::Colours::white);
        g.drawText("IN", 636, 72, 36, 14, juce::Justification::centred);
        g.drawText("OUT", 674, 72, 36, 14, juce::Justification::centred);
        meter(g, 648, inLevel);
        meter(g, 686, outLevel);
    }

    void resized() override
    {
        preset.setBounds(514, 22, 194, 28);
        for (int i = 0; i < 4; ++i)
            knobs[i].s.setBounds(24 + (i % 2) * 308, 104 + (i / 2) * 208, 140, 156);
        boxes[0].setBounds(480, 150, 128, 26);
        boxes[1].setBounds(172, 322, 128, 26);
        boxes[2].setBounds(480, 322, 128, 26);
        for (int i = 0; i < 4; ++i) bars[i].s.setBounds(172 + (i / 2) * 308, 376 + (i % 2) * 50, 128, 24);
        bars[4].s.setBounds(644, 322, 68, 72);
        bars[5].s.setBounds(644, 408, 68, 72);
    }

private:
    struct Control { juce::Slider s; std::unique_ptr<APVTS::SliderAttachment> a; };

    void add(Control& c, const char* id, bool knob)
    {
        c.s.setSliderStyle(knob ? juce::Slider::RotaryHorizontalVerticalDrag : juce::Slider::LinearHorizontal);
        const bool gain = juce::String(id) == "in" || juce::String(id) == "out";
        if (gain) c.s.setSliderStyle(juce::Slider::RotaryHorizontalVerticalDrag);
        if (knob)      c.s.setTextBoxStyle(juce::Slider::TextBoxBelow, false, 70, 20);
        else if (gain) c.s.setTextBoxStyle(juce::Slider::TextBoxBelow, false, 56, 16);
        else           c.s.setTextBoxStyle(juce::Slider::NoTextBox, false, 0, 0);
        if (! knob && ! gain) c.s.setPopupDisplayEnabled(true, false, this);
        addAndMakeVisible(c.s);
        c.a = std::make_unique<APVTS::SliderAttachment>(proc.state, id, c.s);
    }
    void set(const char* id, float value)
    {
        auto* p = proc.state.getParameter(id);
        p->beginChangeGesture();
        p->setValueNotifyingHost(p->convertTo0to1(value));
        p->endChangeGesture();
    }
    void meter(juce::Graphics& g, int x, float level)
    {
        const float v = juce::jlimit(0.0f, 1.0f, (juce::Decibels::gainToDecibels(level) + 60.0f) / 60.0f);
        for (int i = 0; i < 30; ++i)
        {
            const bool on = (float) i < v * 30.0f;
            g.setColour(on ? (i > 26 ? juce::Colours::red : amber) : juce::Colour(0xff121316));
            g.fillRect(x, 302 - i * 7, 12, 5);
        }
    }
    void timerCallback() override
    {
        inLevel = juce::jmax(proc.inPeak.load(), inLevel * 0.85f);
        outLevel = juce::jmax(proc.outPeak.load(), outLevel * 0.85f);
        repaint(640, 90, 70, 220);
    }
    Proc& proc;
    Look look;
    Control knobs[4], bars[6];
    juce::ComboBox boxes[3], preset;
    std::unique_ptr<APVTS::ComboBoxAttachment> boxAtt[3];
    float inLevel = 0, outLevel = 0;
};

juce::AudioProcessorEditor* Proc::createEditor() { return new Editor(*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Proc(); }
