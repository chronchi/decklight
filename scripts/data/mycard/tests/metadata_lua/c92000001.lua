-- ADR 0013 metadata witness setup: place an Extra/Deck position pair before Convulsion of Nature
-- (62966332) reverses the deck. Sequence 0 is the deck top (0x8), sequence 1 the bottom (0x1);
-- after reverse_deck() the top object is the distinct 0x1 card and another deck card is 0x8.
local s,id=GetID()
function s.initial_effect(c)
	local e=Effect.CreateEffect(c)
	e:SetType(EFFECT_TYPE_ACTIVATE)
	e:SetCode(EVENT_FREE_CHAIN)
	e:SetOperation(s.op)
	c:RegisterEffect(e)
end
function s.op(e,tp,eg,ep,ev,re,r,rp)
	Debug.AddCard(423706,tp,tp,LOCATION_DECK,0,POS_FACEDOWN_DEFENSE,true)
	Debug.AddCard(423706,tp,tp,LOCATION_DECK,1,POS_FACEUP_ATTACK,true)
end
